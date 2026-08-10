"""Minimal streaming probability contract for VAD models."""

from __future__ import annotations

from typing import Protocol

from open_voice_agent.vad.frame import PcmFrame


class VadProbabilityModel(Protocol):
    def probability(self, frame: PcmFrame) -> float:
        """Return speech probability in the inclusive range [0, 1]."""

    def reset(self) -> None:
        """Clear recurrent model state before a new independent stream."""
