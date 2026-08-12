"""Corpus-level VAD quality metrics against human-reviewed time intervals."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from open_voice_agent.evaluation.replay_manifest import SpeechInterval
from open_voice_agent.vad.evaluation import VadSegment


@dataclass(frozen=True, slots=True)
class VadQualityMetrics:
    reference_segments: int
    detected_segments: int
    reference_speech_ms: int
    detected_speech_ms: int
    overlap_ms: int
    speech_coverage: float
    false_positive_ms: int
    false_starts: int
    missed_segments: int
    onset_delays_ms: tuple[int, ...]
    endpoint_delays_ms: tuple[int, ...]

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def evaluate_vad_segments(
    reference: tuple[SpeechInterval, ...],
    detected: tuple[VadSegment, ...],
) -> VadQualityMetrics:
    """Compare half-open detected intervals with non-overlapping reference labels."""
    reference_ms = sum(item.end_ms - item.start_ms for item in reference)
    detected_ms = sum(max(0, item.end_ms - item.start_ms) for item in detected)
    overlap_ms = sum(
        _overlap(reference_item.start_ms, reference_item.end_ms, detected_item.start_ms, detected_item.end_ms)
        for reference_item in reference
        for detected_item in detected
    )
    false_starts = sum(
        not any(_overlap(item.start_ms, item.end_ms, candidate.start_ms, candidate.end_ms) for candidate in reference)
        for item in detected
    )
    missed_segments = sum(
        not any(_overlap(item.start_ms, item.end_ms, candidate.start_ms, candidate.end_ms) for candidate in detected)
        for item in reference
    )
    matches = tuple(
        (item, _best_match(item, detected))
        for item in reference
        if any(_overlap(item.start_ms, item.end_ms, candidate.start_ms, candidate.end_ms) for candidate in detected)
    )
    return VadQualityMetrics(
        reference_segments=len(reference),
        detected_segments=len(detected),
        reference_speech_ms=reference_ms,
        detected_speech_ms=detected_ms,
        overlap_ms=overlap_ms,
        speech_coverage=overlap_ms / reference_ms if reference_ms else 1.0,
        false_positive_ms=max(0, detected_ms - overlap_ms),
        false_starts=false_starts,
        missed_segments=missed_segments,
        onset_delays_ms=tuple(match.start_ms - item.start_ms for item, match in matches),
        endpoint_delays_ms=tuple(match.end_ms - item.end_ms for item, match in matches),
    )


def percentile(values: tuple[int, ...], percentile_value: float) -> float | None:
    """Return a nearest-rank percentile, or None when no samples exist."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile_value * len(ordered)))
    return float(ordered[rank - 1])


def summarize_vad_quality(
    metrics: tuple[VadQualityMetrics, ...],
) -> dict[str, Any] | None:
    """Aggregate labeled cases while weighting coverage by speech duration."""
    if not metrics:
        return None
    reference_ms = sum(item.reference_speech_ms for item in metrics)
    overlap_ms = sum(item.overlap_ms for item in metrics)
    endpoint_delays = tuple(
        delay for item in metrics for delay in item.endpoint_delays_ms
    )
    onset_delays = tuple(delay for item in metrics for delay in item.onset_delays_ms)
    return {
        "labeled_cases": len(metrics),
        "reference_segments": sum(item.reference_segments for item in metrics),
        "detected_segments": sum(item.detected_segments for item in metrics),
        "false_starts": sum(item.false_starts for item in metrics),
        "missed_segments": sum(item.missed_segments for item in metrics),
        "speech_coverage": overlap_ms / reference_ms if reference_ms else 1.0,
        "false_positive_ms": sum(item.false_positive_ms for item in metrics),
        "onset_delay_ms": _percentile_summary(onset_delays),
        "endpoint_delay_ms": _percentile_summary(endpoint_delays),
    }


def _percentile_summary(values: tuple[int, ...]) -> dict[str, float | int | None]:
    return {
        "samples": len(values),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
    }


def _best_match(reference: SpeechInterval, detected: tuple[VadSegment, ...]) -> VadSegment:
    matches = [
        candidate
        for candidate in detected
        if _overlap(reference.start_ms, reference.end_ms, candidate.start_ms, candidate.end_ms)
    ]
    return max(
        matches,
        key=lambda candidate: _overlap(reference.start_ms, reference.end_ms, candidate.start_ms, candidate.end_ms),
    )


def _overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> int:
    return max(0, min(end_a, end_b) - max(start_a, start_b))
