"""Reproducible WAV validation for streaming ASR adapters."""

from __future__ import annotations

import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from open_voice_agent.asr.model import StreamingAsr
from open_voice_agent.audio import PcmInputFormat, StreamingPcmNormalizer
from open_voice_agent.vad.frame import PCM_FRAME_MS, PcmFrame


@dataclass(frozen=True, slots=True)
class AsrValidationReport:
    audio_path: str
    audio_duration_ms: int
    processed_frames: int
    partial_updates: int
    final_text: str
    inference_ms: float
    realtime_factor: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RealtimeAsrValidationReport:
    """Timing evidence from feeding canonical frames at their recorded pace."""

    audio_path: str
    audio_duration_ms: int
    processed_frames: int
    partial_updates: int
    first_partial_ms: float | None
    final_text: str
    feed_ms: float
    finish_ms: float
    total_ms: float
    realtime_factor: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_wave_frames(path: Path) -> tuple[list[PcmFrame], int]:
    with wave.open(str(path), "rb") as source:
        input_format = PcmInputFormat(source.getframerate(), source.getnchannels(), source.getsampwidth())
        audio_duration_ms = round(source.getnframes() / source.getframerate() * 1000)
        raw = source.readframes(source.getnframes())

    normalizer = StreamingPcmNormalizer(input_format)
    frames: list[PcmFrame] = []
    for offset in range(0, len(raw), 1_379):
        frames.extend(normalizer.push(raw[offset : offset + 1_379]))
    frames.extend(normalizer.flush(pad=True))
    return frames, audio_duration_ms


def validate_asr_wave(path: Path, recognizer: StreamingAsr) -> AsrValidationReport:
    frames, audio_duration_ms = _load_wave_frames(path)

    partial_updates = 0
    started = time.perf_counter()
    for frame in frames:
        if recognizer.accept(frame) is not None:
            partial_updates += 1
    final = recognizer.finish()
    elapsed = time.perf_counter() - started
    return AsrValidationReport(
        audio_path=str(path),
        audio_duration_ms=audio_duration_ms,
        processed_frames=len(frames),
        partial_updates=partial_updates,
        final_text=final.text if final is not None else "",
        inference_ms=round(elapsed * 1000, 3),
        realtime_factor=round(elapsed / (audio_duration_ms / 1000), 6),
    )


def validate_realtime_asr_wave(path: Path, recognizer: StreamingAsr) -> RealtimeAsrValidationReport:
    """Replay a WAV in real time and separate first-partial and finalization latency."""

    frames, audio_duration_ms = _load_wave_frames(path)
    started = time.perf_counter()
    first_partial_ms: float | None = None
    partial_updates = 0

    for index, frame in enumerate(frames):
        deadline = started + index * PCM_FRAME_MS / 1000
        remaining = deadline - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)
        update = recognizer.accept(frame)
        if update is not None and not update.is_final:
            partial_updates += 1
            if first_partial_ms is None:
                first_partial_ms = round((time.perf_counter() - started) * 1000, 3)

    feed_finished = time.perf_counter()
    final = recognizer.finish()
    finished = time.perf_counter()
    total_seconds = finished - started
    return RealtimeAsrValidationReport(
        audio_path=str(path),
        audio_duration_ms=audio_duration_ms,
        processed_frames=len(frames),
        partial_updates=partial_updates,
        first_partial_ms=first_partial_ms,
        final_text=final.text if final is not None else "",
        feed_ms=round((feed_finished - started) * 1000, 3),
        finish_ms=round((finished - feed_finished) * 1000, 3),
        total_ms=round(total_seconds * 1000, 3),
        realtime_factor=round(total_seconds / (audio_duration_ms / 1000), 6),
    )
