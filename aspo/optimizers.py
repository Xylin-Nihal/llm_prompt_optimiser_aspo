"""Module 5 - normalize (M5.1) and the validate-and-stop removal loop (M5.2).

    optimize_prompt(prompt, model) -> OptimizeResult

1. Intake (M1): an empty prompt raises; a prompt over the context window, or under
   ``min_tokens`` (formula (8), T_min = 200), is returned unchanged.
2. Analyze (M2): task type and complexity C, length in T_M tokens.
3. Normalize (M5.1) P -> P0, no content removed: whitespace, filler phrases in
   instruction-type segments, JSON minify in DATA segments. Normalize is a list of
   edits that never touch a protected span or a structure marker, so P0 keeps the
   same segment ids, roles and spans. P0 is validated once; if it fails, only the
   whitespace edits are kept; if that fails too, the loop starts from P.
4. Removal loop (M5.2, formulas (10)-(11)): rank the removable units of P0 with the
   scorer (M3; default IDF), remove the k_t = max(1, ⌈0.05·|R_t|⌉) lowest, validate
   every f steps (M6, always against the original P). On a failure, restore the
   last validated version and halve k (backoff, decided 2026-12-02); after a pass,
   k doubles back. When a batch of one unit fails, the loop stops (formula (11),
   default). With ``on_unit_failure="skip"`` that unit is kept for good and the loop
   goes on, up to ``max_skips``; eval/loop_probe.py showed this costs answer facts,
   so it is an option, not the default (2026-12-03). A QUESTION segment of up to
   ``small_question_words`` (30) words loses no words; a longer one keeps its question
   phrases ("how much", "which", "is …"), which M1 marks as hard spans (2026-12-08).
   When M2 labels the task REASONING (math, logic), every QUESTION segment loses no
   words, whatever its length: in a word problem every word can change the answer
   ("increased the value by 150%"), and no check can see that (2026-12-08).
   Facts in sentences that share a word with the query (validator check F) are never
   offered for removal.
5. Final check (M6): H and Q on the rebuilt output; if it fails, P is returned.
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any

from .analyzer import AnalyzerConfig, IntentAnalyzer
from .intake import check_intake
from .scorer import Scorer, UnitRef, make_scorer, rank, removal_units
from .segmenter import SegmenterConfig, segment
from .tokenizers import count_tokens, savings
from .types import Segment, SegmentedPrompt, SegmentRole, TaskType, merge_intervals
from .validator import ValidationResult, Validator

R = SegmentRole
__all__ = ["OptimizerConfig", "OptimizeResult", "StepLog", "normalize", "optimize_prompt"]

#: Roles whose text is never normalized (layout or bytes matter).
NO_NORMALIZE = frozenset({R.CODE})
#: Roles where filler phrases are removed (instruction-type text, not documents).
FILLER_ROLES = frozenset({R.SYSTEM, R.INSTRUCTION, R.QUESTION, R.FORMAT, R.OTHER})

# Filler phrases removed only at the start of a sentence (the next letter is capitalised).
_FILLER_INITIAL = re.compile(
    r"(?:i\s+was\s+wondering\s+if\s+you\s+(?:could|can|would)"
    r"|i(?:'d|\s+would)\s+like\s+you\s+to|i\s+(?:want|need)\s+you\s+to"
    r"|(?:could|can|would|will)\s+you(?:\s+(?:please|kindly))?(?:\s+be\s+able\s+to)?"
    r"|(?:please\s+)?kindly|please"
    r"|(?:please\s+)?note\s+that|it\s+is\s+important\s+to\s+note\s+that|it\s+should\s+be\s+noted\s+that"
    r"|basically)\b,?\s+",
    re.IGNORECASE)
# Filler anywhere: "please"/"kindly" between words, ", please" before the end, thanks-in-advance.
_FILLER_ANY = re.compile(
    r"(?<=\s)(?:please|kindly)\s+(?=\w)"
    r"|,\s*please(?=\s*[.!?]|\s*$)"
    r"|\s*(?:thanks|thank\s+you)(?:\s+so\s+much)?\s+in\s+advance\s*[.!]*",
    re.IGNORECASE)
_SPACES = re.compile(r"(?<=\S)( {2,})(?=\S)")
_TRAILING = re.compile(r"[ \t]+(?=\r?\n|$)")
_BLANKS = re.compile(r"(?:[ \t]*\r?\n){3,}")


# =========================================================================== config / results
@dataclass
class OptimizerConfig:
    scorer: str | None = None              # make_scorer() name; None = default (idf)
    batch_ratio: float = 0.05              # k_t = max(1, ⌈ratio·|R_t|⌉)
    k: int | None = None                   # fixed k instead of the ratio (sweeps: 1, 4, 16, 64)
    validate_every: int = 1                # f
    backoff: bool = True                   # on failure: restore, halve k, retry
    max_backoffs: int | None = None        # None = until a batch of one unit fails
    on_unit_failure: str = "stop"          # one-unit batch fails: "stop" | "skip" it (keep, go on)
    max_skips: int = 3                     # with "skip": skipped units allowed before stopping
    min_tokens: int = 200                  # formula (8) T_min; 0 disables the gate
    max_steps: int = 500
    target_reduction: float | None = None  # stop once TR ≥ this (0..1)
    frozen_roles: frozenset[SegmentRole] = frozenset()   # never touched (prefix_freeze)
    protect_roles: frozenset[SegmentRole] = frozenset()   # normalized, but no word removal
    small_question_words: int = 30         # QUESTION segments up to this size lose no words;
                                           # longer ones keep their question phrases (hard spans)
    frozen_question_tasks: frozenset[TaskType] = frozenset({TaskType.REASONING})
                                           # for these M2 tasks, QUESTION segments of any size lose no words
    normalize: bool = True
    fillers: bool = True
    json_minify: bool = True
    validate_normalized: bool = True
    segmenter: SegmenterConfig | None = None


@dataclass
class StepLog:
    step: int
    k: int
    removed: list[str]                     # texts of the units removed in this step
    validated: bool
    passed: bool | None                    # None when not validated this step
    failed: str | None = None
    values: dict[str, float | None] = field(default_factory=dict)   # cos, nli
    tokens: int | None = None              # T_M after the step (if kept)
    ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"step": self.step, "k": self.k, "removed": self.removed,
                "validated": self.validated, "passed": self.passed, "failed": self.failed,
                "values": self.values, "tokens": self.tokens, "ms": round(self.ms, 2)}


@dataclass
class OptimizeResult:
    original: str | list[dict[str, Any]]
    output: str | list[dict[str, Any]]
    optimized: bool                        # False -> output is the original
    stop_reason: str
    model: str
    tokens_before: int
    tokens_after: int
    savings: dict[str, Any]
    normalize_level: str = "none"          # "full" | "whitespace" | "none"
    normalize_edits: dict[str, int] = field(default_factory=dict)
    task: str | None = None
    complexity: float | None = None
    tau: float | None = None
    steps: list[StepLog] = field(default_factory=list)
    units_total: int = 0
    units_removed: int = 0
    skipped: list[str] = field(default_factory=list)   # units kept after failing alone
    soft_retention: float | None = None
    final_check: dict[str, Any] | None = None
    seconds: float = 0.0
    timings: dict[str, float] = field(default_factory=dict)   # seconds per stage

    @property
    def token_reduction(self) -> float:
        return 1 - self.tokens_after / self.tokens_before if self.tokens_before else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"optimized": self.optimized, "stop_reason": self.stop_reason,
                "model": self.model, "tokens_before": self.tokens_before,
                "tokens_after": self.tokens_after, "token_reduction": round(self.token_reduction, 4),
                "savings": self.savings, "normalize_level": self.normalize_level,
                "normalize_edits": self.normalize_edits, "task": self.task,
                "complexity": self.complexity, "tau": self.tau,
                "units_total": self.units_total, "units_removed": self.units_removed,
                "skipped": self.skipped,
                "soft_retention": self.soft_retention, "final_check": self.final_check,
                "seconds": round(self.seconds, 4),
                "timings": {k: round(v, 4) for k, v in self.timings.items()},
                "steps": [s.to_dict() for s in self.steps], "output": self.output}


# =========================================================================== M5.1 normalize
Edit = tuple[int, int, str]          # (start, end, replacement) in segment-text offsets


def _blocked(seg: Segment) -> list[tuple[int, int]]:
    """Intervals no edit may touch: every protected span and structure marker."""
    return merge_intervals([(p.start, p.end) for p in seg.protected] + seg.structure_markers())


def _free(a: int, b: int, blocked) -> bool:
    return not any(s < b and a < e for s, e in blocked)


def _apply_edits(seg: Segment, edits: list[Edit]) -> Segment:
    """Apply non-overlapping edits; shift span offsets and body_start. Spans never
    overlap an edit, so their text is unchanged."""
    if not edits:
        return seg
    edits = sorted(edits)
    out, cursor = [], 0
    for a, b, r in edits:
        out.append(seg.text[cursor:a])
        out.append(r)
        cursor = b
    out.append(seg.text[cursor:])

    def shift(p: int) -> int:
        return p + sum(len(r) - (b - a) for a, b, r in edits if b <= p)

    spans = [replace(p, start=shift(p.start), end=shift(p.end)) for p in seg.protected]
    return replace(seg, text="".join(out), protected=spans, body_start=shift(seg.body_start))


def _sentence_initial(text: str, i: int, body_start: int) -> bool:
    before = text[:i].rstrip(" \t")
    return len(before) <= body_start or before[-1] in ".!?:\n" or before.endswith(("-", "*", "#"))


def _filler_edits(seg: Segment) -> list[Edit]:
    t, blocked, edits = seg.text, _blocked(seg), []
    taken: list[tuple[int, int]] = []

    def add(a: int, b: int, rep: str) -> None:
        if _free(a, b, blocked) and _free(a, b, taken):
            edits.append((a, b, rep))
            taken.append((a, b))

    for m in _FILLER_INITIAL.finditer(t):
        a, b = m.span()
        if not _sentence_initial(t, a, seg.body_start):
            continue
        nxt = t[b:b + 1]
        if nxt.islower() and _free(b, b + 1, blocked):   # "could you summarize" -> "Summarize"
            add(a, b + 1, nxt.upper())
        else:
            add(a, b, "")
    for m in _FILLER_ANY.finditer(t):
        add(*m.span(), "")
    return edits


def _whitespace_edits(seg: Segment) -> list[Edit]:
    t, blocked, edits = seg.text, _blocked(seg), []
    for m in _BLANKS.finditer(t):
        nl = "\r\n" if "\r\n" in m.group() else "\n"
        if _free(*m.span(), blocked):
            edits.append((m.start(), m.end(), nl * 2))
    taken = [(a, b) for a, b, _ in edits]
    for rx, rep in ((_TRAILING, ""), (_SPACES, " ")):
        for m in rx.finditer(t):
            a, b = m.span(1) if rx is _SPACES else m.span()
            if a < b and _free(a, b, blocked) and _free(a, b, taken):
                edits.append((a, b, rep))
                taken.append((a, b))
    return edits


def _json_edits(seg: Segment) -> list[Edit]:
    """Delete whitespace outside string literals if the body parses as JSON."""
    body = seg.text[seg.body_start:]
    try:
        if not isinstance(json.loads(body), (dict, list)):
            return []
    except ValueError:
        return []
    blocked, edits = _blocked(seg), []
    in_str = esc = False
    run = None
    for i, ch in enumerate(body, start=seg.body_start):
        if in_str:
            esc, in_str = (False, True) if esc else (ch == "\\", ch != '"')
            continue
        if ch.isspace():
            run = i if run is None else run
            continue
        if run is not None:
            if _free(run, i, blocked):
                edits.append((run, i, ""))
            run = None
        in_str = ch == '"'
    if run is not None and _free(run, len(seg.text), blocked):
        edits.append((run, len(seg.text), ""))
    return edits


_GAP_TRAILING = re.compile(r"[ \t]+(?=\r?\n)")


def _norm_gap(gap: str) -> str:
    """Whitespace between segments: no trailing spaces, at most one blank line."""
    if gap.strip():
        return gap
    gap = _GAP_TRAILING.sub("", gap)
    return _BLANKS.sub(lambda m: ("\r\n" if "\r\n" in m.group() else "\n") * 2, gap)


def _rebuild(sp: SegmentedPrompt, new_segs: dict[int, Segment],
             gaps: bool = False) -> tuple[SegmentedPrompt, int]:
    """A SegmentedPrompt with some segment texts replaced (and, with ``gaps``, the
    whitespace between segments normalized): sources and segment offsets are
    recomputed so to_text()/to_messages() stay exact. Also returns how many gaps
    changed."""
    sources, segments, changed = [], [], 0
    for si, src in enumerate(sp.sources):
        segs = sorted((s for s in sp.segments if s.source_index == si), key=lambda s: s.start)
        out, cursor, pos = [], 0, 0
        for s in segs:
            gap = src.text[cursor:s.start]
            new_gap = _norm_gap(gap) if gaps else gap
            changed += new_gap != gap
            out.append(new_gap)
            pos += len(new_gap)
            ns = new_segs.get(s.id, s)
            out.append(ns.text)
            segments.append(replace(ns, start=pos, end=pos + len(ns.text)))
            pos += len(ns.text)
            cursor = s.end
        tail = src.text[cursor:]
        new_tail = _norm_gap(tail) if gaps and segs else tail
        changed += new_tail != tail
        out.append(new_tail)
        sources.append(replace(src, text="".join(out)))
    order = {s.id: i for i, s in enumerate(sp.segments)}
    segments.sort(key=lambda s: order[s.id])
    return SegmentedPrompt(sources=sources, segments=segments, messages=sp.messages), changed


def normalize(sp: SegmentedPrompt, *, whitespace: bool = True, fillers: bool = True,
              json_minify: bool = True, frozen_roles: frozenset[SegmentRole] = frozenset()
              ) -> tuple[SegmentedPrompt, dict[str, int]]:
    """M5.1: P -> P0 with the same segment ids, roles and protected spans.

    Returns the normalized prompt and the number of edits of each kind. Protected
    spans and structure markers are byte-identical in P0."""
    counts = {"filler": 0, "whitespace": 0, "json": 0}
    new: dict[int, Segment] = {}
    for seg in sp.segments:
        if seg.role in NO_NORMALIZE or seg.role in frozen_roles:
            continue
        s = seg
        if json_minify and seg.role is R.DATA:
            e = _json_edits(s)
            counts["json"] += len(e)
            s = _apply_edits(s, e)
        if fillers and seg.role in FILLER_ROLES:
            e = _filler_edits(s)
            counts["filler"] += len(e)
            s = _apply_edits(s, e)
        if whitespace and seg.role is not R.DATA:
            e = _whitespace_edits(s)
            counts["whitespace"] += len(e)
            s = _apply_edits(s, e)
        if s.text != seg.text:
            new[seg.id] = s
    out, gap_edits = _rebuild(sp, new, gaps=whitespace)
    counts["whitespace"] += gap_edits
    return (out if new or gap_edits else sp), counts


# =========================================================================== M5.2 loop
def _replacements(sp: SegmentedPrompt, sp0: SegmentedPrompt, removed,
                  units) -> dict[int, str]:
    """Candidate texts, as replacements on the *original* prompt."""
    by_seg: dict[int, list] = {}
    for ref in removed:
        by_seg.setdefault(ref[0], []).append(units[ref])
    orig = {s.id: s.text for s in sp.segments}
    out = {}
    for s in sp0.segments:
        text = s.text_without(by_seg.get(s.id, []))
        if text != orig[s.id]:
            out[s.id] = text
    return out


def _rep0(sp0: SegmentedPrompt, removed, units) -> dict[int, str]:
    """The same candidate as replacements on P0 (to render it with P0's gaps)."""
    by_seg: dict[int, list] = {}
    for ref in removed:
        by_seg.setdefault(ref[0], []).append(units[ref])
    segs = {s.id: s for s in sp0.segments}
    return {sid: segs[sid].text_without(us) for sid, us in by_seg.items()}


def _tokens(texts: list[str], model: str) -> int:
    return sum(count_tokens(t, model) for t in texts)


def _render(sp: SegmentedPrompt, rep: dict[int, str]):
    return sp.to_messages(rep) if sp.is_chat else sp.to_text(rep)


def _values(res: ValidationResult) -> dict[str, float | None]:
    return {k: (None if c.value is None else round(c.value, 4)) for k, c in res.checks.items()
            if k in ("similarity", "nli")}


def optimize_prompt(prompt: str | list[dict[str, Any]], model: str, *,
                    scorer: Scorer | None = None, validator: Validator | None = None,
                    config: OptimizerConfig | None = None) -> OptimizeResult:
    """Normalize P, then remove the lowest-scored units batch by batch until the
    validator fails (formulas (8)-(11)). Always returns a usable prompt: on any
    pass-through or failed final check, ``output`` is the original."""
    cfg = config or OptimizerConfig()
    t0 = time.perf_counter()
    timings: dict[str, float] = {}

    intake = check_intake(prompt, model)             # raises EmptyPromptError
    t = time.perf_counter()
    sp = segment(prompt, cfg.segmenter)
    timings["segment"] = time.perf_counter() - t
    before_texts = [s.text for s in sp.sources]
    tokens_before = _tokens(before_texts, model)

    def unchanged(reason: str, **extra) -> OptimizeResult:
        return OptimizeResult(prompt, prompt, False, reason, model, tokens_before, tokens_before,
                              savings("\n\n".join(before_texts), "\n\n".join(before_texts), model),
                              seconds=time.perf_counter() - t0, timings=timings, **extra)

    if not intake.optimise:
        return unchanged(intake.reason or "intake")
    if tokens_before < cfg.min_tokens:
        return unchanged("too_short")

    t = time.perf_counter()
    analysis = IntentAnalyzer(AnalyzerConfig(target_model=model)).analyze(sp)
    timings["analyze"] = time.perf_counter() - t
    validator = validator or Validator()
    scorer = scorer or make_scorer(cfg.scorer, validator=validator)
    c = analysis.complexity

    # ---------------------------------------------------------------- M5.1
    t = time.perf_counter()
    sp0, level, edits = sp, "none", {}
    if cfg.normalize:
        tries = [("full", dict(fillers=cfg.fillers, json_minify=cfg.json_minify)),
                 ("whitespace", dict(fillers=False, json_minify=cfg.json_minify))]
        failed_counts = None
        for name, kw in tries:
            cand, counts = normalize(sp, frozen_roles=cfg.frozen_roles, **kw)
            if cand is sp or counts == failed_counts:   # nothing (new) to try
                break
            if (not cfg.validate_normalized
                    or validator.validate(sp, _replacements(sp, cand, (), {}), c).passed):
                sp0, level, edits = cand, name, counts
                break
            failed_counts = counts
    timings["normalize"] = time.perf_counter() - t

    # ---------------------------------------------------------------- M5.2
    units = removal_units(sp0)
    frozen = {s.id for s in sp0.segments
              if s.role in cfg.frozen_roles | cfg.protect_roles
              or (s.role is R.QUESTION and (s.word_count <= cfg.small_question_words
                                            or analysis.task in cfg.frozen_question_tasks))}
    # F: facts the answer probably needs are never offered for removal
    facts = validator.related_facts(sp0) if validator.config.check_facts else {}
    fact_refs = {ref for ref, u in units.items()
                 if any(a < u.end and u.start < b for a, b in facts.get(ref[0], ()))}
    removed: frozenset[UnitRef] = frozenset()
    validated = removed
    steps: list[StepLog] = []
    k_cap: int | None = None
    since, backoffs = 0, 0
    kept: set[UnitRef] = set()                       # skipped units: never removed again
    reason = "max_steps"
    last_res: ValidationResult | None = None
    t_score = t_val = 0.0

    def check(cand) -> ValidationResult:
        nonlocal t_val
        tv = time.perf_counter()
        res = validator.validate(sp, _replacements(sp, sp0, cand, units), c)
        t_val += time.perf_counter() - tv
        return res

    for step in range(1, cfg.max_steps + 1):
        ts = time.perf_counter()
        ranked = [x for x in rank(scorer, sp0, removed)
                  if x.ref[0] not in frozen and x.ref not in kept and x.ref not in fact_refs]
        t_score += time.perf_counter() - ts
        if not ranked:
            reason = "exhausted"
            break
        k_full = cfg.k or max(1, math.ceil(cfg.batch_ratio * len(ranked)))
        k = min(k_full, k_cap) if k_cap else k_full
        batch = ranked[:k]
        cand = removed | {x.ref for x in batch}
        since += 1
        log = StepLog(step, len(batch), [x.unit.text for x in batch], False, None)
        f = 1 if k_cap else cfg.validate_every        # validate every step while backing off
        if since < f and len(ranked) > len(batch):
            removed = cand
            steps.append(log)
            continue
        since = 0
        res = check(cand)
        last_res = res
        log.validated, log.passed, log.failed, log.values = True, res.passed, res.failed, _values(res)
        log.ms = res.seconds * 1000
        if res.passed:
            removed = validated = cand
            if k_cap:                                # grow back after a backoff
                k_cap = None if k_cap * 2 >= k_full else k_cap * 2
            log.tokens = _tokens(sp0.reconstruct_sources(_rep0(sp0, removed, units)), model)
            steps.append(log)
            if cfg.target_reduction is not None and \
                    1 - log.tokens / tokens_before >= cfg.target_reduction:
                reason = "target_reached"
                break
            continue
        steps.append(log)
        removed = validated                          # formula (11): restore
        reason = f"validator:{res.failed}"
        size = len(cand - validated)
        if size <= 1 and cfg.on_unit_failure == "skip" and len(batch) == 1:
            if len(kept) >= cfg.max_skips:
                reason = "max_skips"
                break
            kept.add(batch[0].ref)                   # keep this unit, try the others
            log.failed = f"{res.failed} (skipped)"
            continue
        if not cfg.backoff or size <= 1 or (cfg.max_backoffs is not None
                                            and backoffs >= cfg.max_backoffs):
            break
        backoffs += 1
        k_cap = max(1, len(batch) // 2)
    else:
        reason = "max_steps"

    if removed != validated:                         # unvalidated tail (f > 1)
        res = check(removed)
        last_res = res
        if not res.passed:
            removed = validated
    timings["score"], timings["validate"] = t_score, t_val

    # ---------------------------------------------------------------- final check
    rep = _replacements(sp, sp0, removed, units)
    rep0 = _rep0(sp0, removed, units)
    output = _render(sp0, rep0)
    final = validator.final_check(sp, rep, output)
    if not final.passed:
        res = unchanged("final_check_failed", final_check=final.to_dict())
        return res
    after_texts = sp0.reconstruct_sources(rep0)
    tokens_after = _tokens(after_texts, model)
    return OptimizeResult(
        original=prompt, output=output, optimized=bool(rep), stop_reason=reason, model=model,
        tokens_before=tokens_before, tokens_after=tokens_after,
        savings=savings("\n\n".join(before_texts), "\n\n".join(after_texts), model),
        normalize_level=level, normalize_edits=edits, task=analysis.task.value,
        complexity=round(c, 4), tau=last_res.tau if last_res is not None else None, steps=steps,
        units_total=len(units), units_removed=len(removed),
        skipped=[units[r].text for r in units if r in kept],
        soft_retention=final.soft_retention, final_check=final.to_dict(),
        seconds=time.perf_counter() - t0, timings=timings)


# =========================================================================== CLI
def main(argv: list[str] | None = None) -> None:
    import argparse
    import sys
    ap = argparse.ArgumentParser(prog="python -m aspo.optimizers",
                                 description="Optimize a prompt (normalize + removal loop).")
    ap.add_argument("file", nargs="?", help="prompt file (.txt, or .json chat messages); stdin if omitted")
    ap.add_argument("-m", "--model", default="gpt-4o-mini", help="target model (default gpt-4o-mini)")
    ap.add_argument("-s", "--scorer", default=None, help="idf (default), drift, drift-word, random")
    ap.add_argument("--min-tokens", type=int, default=200, help="formula (8) gate; 0 disables")
    ap.add_argument("--target", type=float, default=None, help="stop at this token reduction (0..1)")
    ap.add_argument("--no-nli", action="store_true", help="skip the NLI check (faster)")
    ap.add_argument("--json", action="store_true", help="print the full JSON report")
    a = ap.parse_args(argv)
    raw = open(a.file, encoding="utf-8").read() if a.file else sys.stdin.read()
    prompt = json.loads(raw) if a.file and a.file.endswith(".json") else raw
    from .validator import ValidatorConfig
    v = Validator(ValidatorConfig(check_nli=not a.no_nli))
    r = optimize_prompt(prompt, a.model, validator=v, config=OptimizerConfig(
        scorer=a.scorer, min_tokens=a.min_tokens, target_reduction=a.target))
    if a.json:
        print(json.dumps(r.to_dict(), indent=2, ensure_ascii=False))
        return
    out = r.output if isinstance(r.output, str) else json.dumps(r.output, indent=2, ensure_ascii=False)
    print(out)
    print(f"\n--- {r.model}: {r.tokens_before} -> {r.tokens_after} tokens "
          f"(-{r.token_reduction:.1%}) | stop: {r.stop_reason} | normalize: {r.normalize_level} "
          f"| steps: {len(r.steps)} | {r.seconds:.2f} s")
    for s in r.steps:
        mark = "pass" if s.passed else ("FAIL " + str(s.failed) if s.validated else "-")
        print(f"  {s.step:3} k={s.k:<3} {mark:22} {s.values}  {' '.join(s.removed)[:70]}")


if __name__ == "__main__":
    main()
