"""ASPO - Adaptive Semantic Prompt Optimization Framework."""

from .analyzer import AnalyzerConfig, IntentAnalyzer, analyze
from .intake import EmptyPromptError, IntakeResult, check_intake
from .optimizers import OptimizeResult, OptimizerConfig, normalize, optimize_prompt
from .protected import detect_protected_spans
from .scorer import (DEFAULT_SCORER, DriftScorer, IDFScorer, RandomScorer, ScoredUnit, apply_removals,
                     make_scorer, rank, removal_units)
from .segmenter import Segmenter, SegmenterConfig, segment
from .tokenizers import (
    ModelPrice,
    TokenizerInfo,
    context_window,
    count_tokens,
    price_per_token,
    savings,
    tokenizer_info,
)
from .types import (
    IntentAnalysis,
    ProtectedSpan,
    RemovalUnit,
    Segment,
    SegmentedPrompt,
    SegmentRole,
    SpanKind,
    TaskType,
    Tier,
    span_tier,
)
from .validator import CheckResult, ValidationResult, Validator, ValidatorConfig, tau

__all__ = [
    "optimize",
    "optimize_prompt",
    "OptimizerConfig",
    "OptimizeResult",
    "normalize",
    "IDFScorer",
    "make_scorer",
    "DEFAULT_SCORER",
    "DriftScorer",
    "RandomScorer",
    "ScoredUnit",
    "rank",
    "removal_units",
    "apply_removals",
    "Validator",
    "ValidatorConfig",
    "ValidationResult",
    "CheckResult",
    "tau",
    "check_intake",
    "IntakeResult",
    "EmptyPromptError",
    "context_window",
    "count_tokens",
    "tokenizer_info",
    "price_per_token",
    "savings",
    "TokenizerInfo",
    "ModelPrice",
    "Segmenter",
    "SegmenterConfig",
    "segment",
    "detect_protected_spans",
    "IntentAnalyzer",
    "AnalyzerConfig",
    "analyze",
    "IntentAnalysis",
    "TaskType",
    "Segment",
    "SegmentedPrompt",
    "SegmentRole",
    "SpanKind",
    "ProtectedSpan",
    "Tier",
    "span_tier",
    "RemovalUnit",
]
__version__ = "0.1.0"

_VALIDATORS: dict = {}


def optimize(prompt, model: str = "gpt-4o-mini", *, validator_config: ValidatorConfig | None = None,
             **config) -> OptimizeResult:
    """Library entry point (M8): ``aspo.optimize(prompt, model)`` -> OptimizeResult.

    ``prompt`` is a string or a list of chat messages; ``result.output`` has the same
    shape and is the original whenever nothing passed the validator. ``config`` takes
    any OptimizerConfig field (``scorer``, ``k``, ``min_tokens``, ...). The validator's
    models load once per process and are reused across calls."""
    key = repr(validator_config)
    if key not in _VALIDATORS:
        _VALIDATORS[key] = Validator(validator_config or ValidatorConfig())
    return optimize_prompt(prompt, model, validator=_VALIDATORS[key], config=OptimizerConfig(**config))
