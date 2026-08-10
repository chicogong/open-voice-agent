"""Multi-model, multi-profile VAD comparison harness."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from open_voice_agent.vad.evaluation import validate_wave
from open_voice_agent.vad.model_store import sha256_file
from open_voice_agent.vad.processor import VadProcessor
from open_voice_agent.vad.profiles import COMPARISON_PROFILES, VadProfile
from open_voice_agent.vad.silero import SileroVadOnnx


@dataclass(frozen=True, slots=True)
class VadModelSpec:
    label: str
    path: Path


@dataclass(frozen=True, slots=True)
class VadComparisonResult:
    model: str
    model_sha256: str
    profile: str
    inference_ms: float
    realtime_factor: float
    speech_frames: int
    segment_count: int
    detected_audio_ms: int
    model_speech_covered_frames: int
    model_speech_coverage: float
    extra_audio_ms: int
    segments: tuple[dict[str, int], ...]
    unsupported_parameters: tuple[str, ...]
    policy_diagnostics: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def compare_vad(
    wav_path: Path,
    models: tuple[VadModelSpec, ...],
    profiles: tuple[VadProfile, ...] = COMPARISON_PROFILES,
) -> tuple[VadComparisonResult, ...]:
    results: list[VadComparisonResult] = []
    for model_spec in models:
        checksum = sha256_file(model_spec.path)
        for profile in profiles:
            policy = profile.build_policy()
            processor = VadProcessor(SileroVadOnnx(model_spec.path), policy)
            report = validate_wave(wav_path, processor)
            diagnostics = getattr(policy, "diagnostics", {})
            results.append(
                VadComparisonResult(
                    model=model_spec.label,
                    model_sha256=checksum,
                    profile=profile.name,
                    inference_ms=report.inference_ms,
                    realtime_factor=report.realtime_factor,
                    speech_frames=report.speech_frames,
                    segment_count=len(report.segments),
                    detected_audio_ms=report.detected_audio_ms,
                    model_speech_covered_frames=report.model_speech_covered_frames,
                    model_speech_coverage=report.model_speech_coverage,
                    extra_audio_ms=report.extra_audio_ms,
                    segments=tuple(asdict(segment) for segment in report.segments),
                    unsupported_parameters=profile.unsupported_parameters,
                    policy_diagnostics=dict(diagnostics),
                )
            )
    return tuple(results)
