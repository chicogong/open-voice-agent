"""Zero-dependency accuracy, numeric fidelity, and EOU/turn-taking benchmarks."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

from open_voice_agent.runtime.smart_turn import EndOfTurnPredictor, EotObservation

_PUNCT_WS_RE = re.compile(r"[\s，。！？,.!?;；:：、'\"“”‘’()（）\[\]【】]")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def _levenshtein(a: Sequence[str], b: Sequence[str]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def normalize_for_accuracy(text: str) -> str:
    """Lowercase and strip punctuation/whitespace for CER comparison."""
    return _PUNCT_WS_RE.sub("", text.lower())


def char_error_rate(reference: str, hypothesis: str) -> float:
    """Compute normalized character error rate (0.0 = exact match)."""
    ref = normalize_for_accuracy(reference)
    hyp = normalize_for_accuracy(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(list(ref), list(hyp)) / len(ref)


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute whitespace-tokenized word error rate for Latin/mixed text."""
    ref_tokens = [re.sub(r"[^\w]+", "", tok.lower()) for tok in reference.split()]
    hyp_tokens = [re.sub(r"[^\w]+", "", tok.lower()) for tok in hypothesis.split()]
    ref_tokens = [t for t in ref_tokens if t]
    hyp_tokens = [t for t in hyp_tokens if t]
    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0
    return _levenshtein(ref_tokens, hyp_tokens) / len(ref_tokens)


def extract_numbers(text: str) -> tuple[str, ...]:
    """Extract canonical numeric tokens (integers and decimals) in order."""
    normalized = text.replace(",", "")
    return tuple(_NUM_RE.findall(normalized))


def numeric_exact_match_rate(pairs: Sequence[tuple[str, str]]) -> float:
    """Share of (source, output) pairs preserving every numeric value exactly."""
    checked = [(extract_numbers(src), extract_numbers(out)) for src, out in pairs]
    with_nums = [(s, o) for s, o in checked if s]
    if not with_nums:
        return 1.0
    hits = sum(1 for src_nums, out_nums in with_nums if all(n in out_nums for n in src_nums))
    return hits / len(with_nums)


def percentile_summary(samples: Sequence[float]) -> dict[str, float | int | None]:
    """Return count, P50, P95, and max for a sequence of millisecond samples."""
    if not samples:
        return {"count": 0, "p50_ms": None, "p95_ms": None, "max_ms": None}
    ordered = sorted(samples)

    def _pick(q: float) -> float:
        idx = max(0, math.ceil(q * len(ordered)) - 1)
        return round(ordered[idx], 2)

    return {
        "count": len(ordered),
        "p50_ms": _pick(0.50),
        "p95_ms": _pick(0.95),
        "max_ms": round(ordered[-1], 2),
    }


@dataclass(frozen=True, slots=True)
class EotCase:
    """Labeled End-of-Turn / backchannel / hesitation evaluation item."""

    name: str
    observation: EotObservation
    expected_label: str  # "complete" | "backchannel" | "hesitation"


@dataclass(frozen=True, slots=True)
class EotEvaluationReport:
    """Aggregated EOT accuracy metrics by behavior category."""

    total: int
    correct: int
    accuracy: float
    by_label: dict[str, float]
    mismatches: tuple[str, ...]


DEFAULT_EOT_CASES: tuple[EotCase, ...] = (
    EotCase(
        "zh_question",
        EotObservation("今天北京天气怎么样？", True, 500, 1200, False, False, False),
        "complete",
    ),
    EotCase(
        "zh_command",
        EotObservation("帮我查一下订单1024的状态。", True, 450, 1400, False, False, False),
        "complete",
    ),
    EotCase(
        "en_question",
        EotObservation("What is our P95 latency today?", True, 480, 1500, False, False, False),
        "complete",
    ),
    EotCase(
        "zh_backchannel_en",
        EotObservation("嗯嗯", False, 150, 260, True, False, False),
        "backchannel",
    ),
    EotCase(
        "zh_backchannel_ok",
        EotObservation("好的", False, 160, 280, True, False, False),
        "backchannel",
    ),
    EotCase(
        "en_backchannel_ok",
        EotObservation("mm-hmm", False, 140, 240, True, False, False),
        "backchannel",
    ),
    EotCase(
        "en_backchannel_right",
        EotObservation("okay", False, 120, 220, True, False, False),
        "backchannel",
    ),
    EotCase(
        "zh_hesitation_ranhou",
        EotObservation("我先查一下然后", False, 350, 900, False, False, False),
        "hesitation",
    ),
    EotCase(
        "zh_hesitation_comma",
        EotObservation("关于价格，", False, 320, 700, False, False, False),
        "hesitation",
    ),
    EotCase(
        "en_hesitation_and",
        EotObservation("Let me check the logs and", False, 340, 950, False, False, False),
        "hesitation",
    ),
)


def classify_eot_prediction(
    complete_prob: float,
    backchannel_prob: float,
    incomplete_pause_prob: float,
) -> str:
    """Map predictor probabilities to canonical EOT evaluation label."""
    if backchannel_prob >= 0.6:
        return "backchannel"
    if incomplete_pause_prob >= 0.5 and complete_prob < 0.6:
        return "hesitation"
    if complete_prob >= 0.5:
        return "complete"
    return "hesitation"


def evaluate_eot_suite(
    predictor: EndOfTurnPredictor,
    cases: Sequence[EotCase] = DEFAULT_EOT_CASES,
) -> EotEvaluationReport:
    """Run a labeled EOT suite against any ``EndOfTurnPredictor`` implementation."""
    totals: dict[str, int] = {}
    hits: dict[str, int] = {}
    mismatches: list[str] = []
    for case in cases:
        pred = predictor.predict(case.observation)
        got = classify_eot_prediction(
            pred.complete_probability,
            pred.backchannel_probability,
            pred.incomplete_pause_probability,
        )
        totals[case.expected_label] = totals.get(case.expected_label, 0) + 1
        if got == case.expected_label:
            hits[case.expected_label] = hits.get(case.expected_label, 0) + 1
        else:
            mismatches.append(f"{case.name}: expected={case.expected_label} got={got}")
    total = len(cases)
    correct = sum(hits.values())
    by_label = {label: round(hits.get(label, 0) / count, 4) for label, count in totals.items()}
    return EotEvaluationReport(
        total=total,
        correct=correct,
        accuracy=round(correct / total, 4) if total else 1.0,
        by_label=by_label,
        mismatches=tuple(mismatches),
    )


def append_jsonl_record(path: str | object, record: dict[str, object]) -> None:
    """Append one JSONL latency or accuracy benchmark record atomically per line."""
    import json
    from pathlib import Path

    target = Path(str(path))
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
