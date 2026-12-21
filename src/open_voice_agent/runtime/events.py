"""Typed events shared by the provider-neutral runtime."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from time import monotonic_ns
from types import MappingProxyType
from typing import Any

from open_voice_agent.runtime.providers import ProviderStage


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


class SessionLifecycleState(str, Enum):
    READY = "ready"
    CLOSED = "closed"


class TurnPolicyAction(str, Enum):
    SPEECH_INTERRUPTION = "speech_interruption"
    TURN_REPLACEMENT = "turn_replacement"


@dataclass(frozen=True, slots=True)
class SessionLifecycleEvent:
    """A transport-neutral logical-session lifecycle transition."""

    session_id: str
    state: SessionLifecycleState
    timestamp_ns: int = field(default_factory=monotonic_ns)
    sequence: int = 0


@dataclass(frozen=True, slots=True)
class TurnStateEvent:
    """A turn transition identified independently from a wire protocol."""

    session_id: str
    turn_id: int
    round_id: str
    state: RoundState
    timestamp_ns: int = field(default_factory=monotonic_ns)
    sequence: int = 0


@dataclass(frozen=True, slots=True)
class AssistantTextEvent:
    session_id: str
    turn_id: int
    round_id: str
    delta: str
    text: str
    is_final: bool
    timestamp_ns: int = field(default_factory=monotonic_ns)
    sequence: int = 0


@dataclass(frozen=True, slots=True)
class PlaybackStateEvent:
    session_id: str
    turn_id: int
    round_id: str
    generated_ms: int
    sent_ms: int
    played_ms: int
    generated_frames: int
    sent_frames: int
    played_frames: int
    played_text: str
    interrupted: bool
    timestamp_ns: int = field(default_factory=monotonic_ns)
    sequence: int = 0


@dataclass(frozen=True, slots=True)
class SessionErrorEvent:
    session_id: str
    stage: ProviderStage
    message: str
    turn_id: int | None = None
    round_id: str | None = None
    timestamp_ns: int = field(default_factory=monotonic_ns)
    sequence: int = 0


@dataclass(frozen=True, slots=True)
class TurnCancelledEvent:
    session_id: str
    turn_id: int
    round_id: str
    reason: str
    timestamp_ns: int = field(default_factory=monotonic_ns)
    sequence: int = 0


@dataclass(frozen=True, slots=True)
class TurnPolicyRejectedEvent:
    session_id: str
    action: TurnPolicyAction
    reason: str
    turn_id: int | None = None
    round_id: str | None = None
    timestamp_ns: int = field(default_factory=monotonic_ns)
    sequence: int = 0


@dataclass(frozen=True, slots=True)
class TurnDecisionEvent:
    """Observable causal turn-taking directive emitted by a TurnDecisionEngine."""

    session_id: str
    action: str
    reason: str
    engine: str
    decided_at_ms: int
    is_current: bool = True
    turn_id: int | None = None
    round_id: str | None = None
    timestamp_ns: int = field(default_factory=monotonic_ns)
    sequence: int = 0


@dataclass(frozen=True, slots=True)
class TurnLatencyEvent:
    session_id: str
    turn_id: int
    round_id: str
    milestones_ms: Mapping[str, float]
    durations_ms: Mapping[str, float]
    interrupted: bool
    timestamp_ns: int = field(default_factory=monotonic_ns)
    sequence: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "milestones_ms", MappingProxyType(dict(self.milestones_ms)))
        object.__setattr__(self, "durations_ms", MappingProxyType(dict(self.durations_ms)))


@dataclass(frozen=True, slots=True)
class ToolCallEvent:
    """Observable event emitted when an LLM invokes a registered tool."""

    session_id: str
    turn_id: int
    round_id: str
    call_id: str
    name: str
    arguments: Mapping[str, Any]
    timestamp_ns: int = field(default_factory=monotonic_ns)
    sequence: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "arguments", MappingProxyType(dict(self.arguments)))


@dataclass(frozen=True, slots=True)
class ToolResultEvent:
    """Observable event emitted after a tool handler finishes or fails."""

    session_id: str
    turn_id: int
    round_id: str
    call_id: str
    name: str
    output: str
    is_error: bool = False
    timestamp_ns: int = field(default_factory=monotonic_ns)
    sequence: int = 0


SessionEvent = (
    SessionLifecycleEvent
    | TurnStateEvent
    | AssistantTextEvent
    | PlaybackStateEvent
    | SessionErrorEvent
    | TurnCancelledEvent
    | TurnPolicyRejectedEvent
    | TurnDecisionEvent
    | TurnLatencyEvent
    | ToolCallEvent
    | ToolResultEvent
)
