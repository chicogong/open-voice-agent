"""Canonical input format for streaming VAD inference."""

from __future__ import annotations

import math
from array import array
from dataclasses import dataclass
from sys import byteorder

PCM_SAMPLE_RATE = 16_000
PCM_CHANNELS = 1
PCM_SAMPLE_WIDTH = 2
PCM_SAMPLES_PER_FRAME = 512
PCM_FRAME_BYTES = PCM_SAMPLES_PER_FRAME * PCM_SAMPLE_WIDTH
PCM_FRAME_MS = 32


@dataclass(frozen=True, slots=True)
class PcmFrame:
    """Exactly 32ms of mono, little-endian signed PCM16 at 16kHz."""

    sequence: int
    data: bytes
    sample_rate: int = PCM_SAMPLE_RATE
    channels: int = PCM_CHANNELS
    sample_width: int = PCM_SAMPLE_WIDTH

    def __post_init__(self) -> None:
        if self.sequence < 0:
            raise ValueError("sequence must not be negative")
        if self.sample_rate != PCM_SAMPLE_RATE:
            raise ValueError(f"sample_rate must be {PCM_SAMPLE_RATE}")
        if self.channels != PCM_CHANNELS:
            raise ValueError("channels must be 1")
        if self.sample_width != PCM_SAMPLE_WIDTH:
            raise ValueError("sample_width must be 2")
        if len(self.data) != PCM_FRAME_BYTES:
            raise ValueError(f"data must contain {PCM_FRAME_BYTES} bytes")

    @property
    def start_ms(self) -> int:
        return self.sequence * PCM_FRAME_MS

    @property
    def rms_dbfs(self) -> float:
        samples = array("h")
        samples.frombytes(self.data)
        if byteorder != "little":
            samples.byteswap()
        square_mean = sum(sample * sample for sample in samples) / len(samples)
        if square_mean == 0:
            return -120.0
        return 20.0 * math.log10(math.sqrt(square_mean) / 32768.0)
