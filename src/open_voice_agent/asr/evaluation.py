"""Reproducible WAV validation for streaming ASR adapters."""

from __future__ import annotations

import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from open_voice_agent.asr.model import StreamingAsr
from open_voice_agent.audio import PcmInputFormat, StreamingPcmNormalizer
from open_voice_agent.vad.frame import PcmFrame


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


def validate_asr_wave(path: Path, recognizer: StreamingAsr) -> AsrValidationReport:
    with wave.open(str(path), "rb") as source:
        input_format = PcmInputFormat(source.getframerate(), source.getnchannels(), source.getsampwidth())
        audio_duration_ms = round(source.getnframes() / source.getframerate() * 1000)
        raw = source.readframes(source.getnframes())

    normalizer = StreamingPcmNormalizer(input_format)
    frames: list[PcmFrame] = []
    for offset in range(0, len(raw), 1_379):
        frames.extend(normalizer.push(raw[offset : offset + 1_379]))
    frames.extend(normalizer.flush(pad=True))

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
