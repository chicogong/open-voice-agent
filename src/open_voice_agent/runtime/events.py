"""Typed events shared by the provider-neutral runtime."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from time import monotonic_ns
from typing import Any


class RoundState(str, Enum):
    CREATED = "created"
    TRANSCRIBING = "transcribing"
    THINKING = "thinking"
    SPEAKING = "speaking"
    COMPLETED = "completed"
    INTERRUPTED = "interrupted"
    FAILED = "failed"

    @property
    def is_terminal(self) -> bool:
        return self in {self.COMPLETED, self.INTERRUPTED, self.FAILED}


class RoundEventType(str, Enum):
    ROUND_STARTED = "round_started"
    TRANSCRIPTION_STARTED = "transcription_started"
    TRANSCRIPT_FINAL = "transcript_final"
    FIRST_AUDIO = "first_audio"
    ROUND_COMPLETED = "round_completed"
    ROUND_INTERRUPTED = "round_interrupted"
    ROUND_FAILED = "round_failed"
    STALE_EVENT_REJECTED = "stale_event_rejected"


@dataclass(frozen=True, slots=True)
class RoundEvent:
    session_id: str
    round_id: str
    sequence: int
    type: RoundEventType
    state: RoundState
    timestamp_ns: int = field(default_factory=monotonic_ns)
    data: Mapping[str, Any] = field(default_factory=dict)
