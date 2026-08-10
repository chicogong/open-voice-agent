"""Audio units exchanged between TTS, playback, and transports."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AudioFrame:
    """One ordered, acknowledgeable unit of synthesized audio."""

    round_id: str
    frame_id: str
    payload: bytes
    duration_ms: int
    text: str = ""
    sample_rate: int = 24_000
    channels: int = 1
    sample_width: int = 2

    def __post_init__(self) -> None:
        if not self.round_id:
            raise ValueError("round_id must not be empty")
        if not self.frame_id:
            raise ValueError("frame_id must not be empty")
        if self.duration_ms <= 0:
            raise ValueError("duration_ms must be positive")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if self.channels <= 0:
            raise ValueError("channels must be positive")
        if self.sample_width <= 0:
            raise ValueError("sample_width must be positive")
