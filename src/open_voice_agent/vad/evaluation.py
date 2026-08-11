"""Reproducible WAV replay and VAD latency measurements."""

from __future__ import annotations

import statistics
import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from open_voice_agent.vad.frame import PCM_FRAME_BYTES, PCM_FRAME_MS, PCM_SAMPLE_RATE, PcmFrame
from open_voice_agent.vad.policy import VadEventType
from open_voice_agent.vad.processor import VadProcessor


@dataclass(frozen=True, slots=True)
class VadSegment:
    start_ms: int
    end_ms: int


@dataclass(frozen=True, slots=True)
class VadValidationReport:
    audio_path: str
    audio_duration_ms: int
    processed_frames: int
    inference_ms: float
    realtime_factor: float
    probability_min: float
    probability_p50: float
    probability_p95: float
    probability_max: float
    speech_frames: int
    detected_audio_ms: int
    model_speech_covered_frames: int
    model_speech_coverage: float
    extra_audio_ms: int
    segments: tuple[VadSegment, ...]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_frames(frames: tuple[PcmFrame, ...], processor: VadProcessor) -> tuple[VadSegment, ...]:
    """Run canonical frames through a reset processor and return endpoint intervals."""
    segments: list[VadSegment] = []
    open_start_ms: int | None = None
    processor.reset()
    try:
        for frame in frames:
            _, event = processor.process(frame)
            if event is not None and event.type is VadEventType.SPEECH_START:
                previous_end_ms = segments[-1].end_ms if segments else 0
                open_start_ms = max(
                    previous_end_ms,
                    event.frame_sequence * PCM_FRAME_MS - len(event.pre_roll) * PCM_FRAME_MS,
                )
            elif (
                event is not None
                and event.type is VadEventType.SPEECH_END
                and open_start_ms is not None
            ):
                segments.append(
                    VadSegment(
                        start_ms=open_start_ms,
                        end_ms=(event.frame_sequence + 1) * PCM_FRAME_MS,
                    )
                )
                open_start_ms = None
        audio_duration_ms = len(frames) * PCM_FRAME_MS
        if open_start_ms is not None:
            segments.append(VadSegment(start_ms=open_start_ms, end_ms=audio_duration_ms))
        return tuple(
            VadSegment(
                start_ms=min(segment.start_ms, audio_duration_ms),
                end_ms=min(segment.end_ms, audio_duration_ms),
            )
            for segment in segments
        )
    finally:
        processor.reset()


def validate_wave(path: Path, processor: VadProcessor) -> VadValidationReport:
    probabilities: list[float] = []
    segments: list[VadSegment] = []
    open_start_ms: int | None = None

    started = time.perf_counter()
    with wave.open(str(path), "rb") as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate(), source.getcomptype()) != (
            1,
            2,
            PCM_SAMPLE_RATE,
            "NONE",
        ):
            raise ValueError("WAV must be uncompressed mono PCM16 at 16000Hz")
        total_frames = source.getnframes()
        sequence = 0
        while data := source.readframes(PCM_FRAME_BYTES // 2):
            if len(data) < PCM_FRAME_BYTES:
                data += bytes(PCM_FRAME_BYTES - len(data))
            probability, event = processor.process(PcmFrame(sequence=sequence, data=data))
            probabilities.append(probability)
            if event is not None and event.type is VadEventType.SPEECH_START:
                previous_end_ms = segments[-1].end_ms if segments else 0
                open_start_ms = max(previous_end_ms, event.frame_sequence * 32 - len(event.pre_roll) * 32)
            elif event is not None and event.type is VadEventType.SPEECH_END and open_start_ms is not None:
                segments.append(VadSegment(start_ms=open_start_ms, end_ms=(event.frame_sequence + 1) * 32))
                open_start_ms = None
            sequence += 1
    inference_s = time.perf_counter() - started
    audio_duration_ms = round(total_frames / PCM_SAMPLE_RATE * 1000)
    if open_start_ms is not None:
        segments.append(VadSegment(start_ms=open_start_ms, end_ms=audio_duration_ms))
    if not probabilities:
        raise ValueError("WAV contains no audio frames")

    segments = [
        VadSegment(start_ms=min(segment.start_ms, audio_duration_ms), end_ms=min(segment.end_ms, audio_duration_ms))
        for segment in segments
    ]
    ordered = sorted(probabilities)
    speech_frames = sum(probability >= 0.5 for probability in probabilities)
    covered_speech_frames = sum(
        probability >= 0.5
        and any(segment.start_ms <= index * 32 < segment.end_ms for segment in segments)
        for index, probability in enumerate(probabilities)
    )
    detected_audio_ms = sum(segment.end_ms - segment.start_ms for segment in segments)
    return VadValidationReport(
        audio_path=str(path),
        audio_duration_ms=audio_duration_ms,
        processed_frames=len(probabilities),
        inference_ms=round(inference_s * 1000, 3),
        realtime_factor=round(inference_s / (audio_duration_ms / 1000), 6),
        probability_min=min(probabilities),
        probability_p50=statistics.median(probabilities),
        probability_p95=ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))],
        probability_max=max(probabilities),
        speech_frames=speech_frames,
        detected_audio_ms=detected_audio_ms,
        model_speech_covered_frames=covered_speech_frames,
        model_speech_coverage=covered_speech_frames / speech_frames if speech_frames else 1.0,
        extra_audio_ms=max(0, detected_audio_ms - covered_speech_frames * 32),
        segments=tuple(segments),
    )
