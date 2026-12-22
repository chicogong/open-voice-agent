"""Typed server-to-browser messages for browser protocol v1."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Protocol, TypeAlias

from open_voice_agent.protocol.browser import PROTOCOL_VERSION
from open_voice_agent.runtime.events import (
    AssistantTextEvent,
    PlaybackStateEvent,
    SessionErrorEvent,
    SessionEvent,
    SessionLifecycleEvent,
    ToolCallEvent,
    ToolResultEvent,
    TurnCancelledEvent,
    TurnDecisionEvent,
    TurnLatencyEvent,
    TurnPolicyRejectedEvent,
    TurnStateEvent,
)


class BrowserServerMessage(Protocol):
    """A typed browser message with a JSON-compatible representation."""

    def as_dict(self) -> dict[str, object]: ...


class BrowserServerMessageError(ValueError):
    """A trusted runtime event cannot be represented by protocol v1."""


@dataclass(frozen=True, slots=True)
class PcmFormat:
    sample_rate: int
    channels: int
    sample_width: int


@dataclass(frozen=True, slots=True)
class VadFormat:
    sample_rate: int
    channels: int
    frame_samples: int
    frame_ms: int


@dataclass(frozen=True, slots=True)
class FeatureStatus:
    enabled: bool


@dataclass(frozen=True, slots=True)
class ReadyMessage:
    input: PcmFormat
    vad: VadFormat
    asr: FeatureStatus
    llm: FeatureStatus
    tts: FeatureStatus
    knowledge: FeatureStatus | None = None
    memory: FeatureStatus | None = None
    tools: tuple[str, ...] | None = None
    vad_profile: str | None = None
    mode: str | None = None

    def as_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "type": "ready",
            "protocol_version": PROTOCOL_VERSION,
            "input": asdict(self.input),
            "vad": asdict(self.vad),
            "asr": asdict(self.asr),
            "llm": asdict(self.llm),
            "tts": asdict(self.tts),
        }
        if self.knowledge is not None:
            payload["knowledge"] = asdict(self.knowledge)
        if self.memory is not None:
            payload["memory"] = asdict(self.memory)
        if self.tools is not None:
            payload["tools"] = list(self.tools)
        if self.vad_profile is not None:
            payload["vad_profile"] = self.vad_profile
        if self.mode is not None:
            payload["mode"] = self.mode
        return payload


@dataclass(frozen=True, slots=True)
class LevelMessage:
    processed_frames: int
    audio_duration_ms: int
    probability: float
    peak_probability: float
    energy_dbfs: float
    state: str

    def as_dict(self) -> dict[str, object]:
        return {"type": "level", **asdict(self)}


@dataclass(frozen=True, slots=True)
class VadEventMessage:
    event: str
    at_ms: int
    probability: float
    energy_dbfs: float
    noise_floor_dbfs: float
    speech_duration_ms: int

    def as_dict(self) -> dict[str, object]:
        return {"type": "vad_event", **asdict(self)}


@dataclass(frozen=True, slots=True)
class TranscriptMessage:
    utterance_id: int
    text: str
    is_final: bool
    at_ms: int

    def as_dict(self) -> dict[str, object]:
        return {"type": "transcript", **asdict(self)}


@dataclass(frozen=True, slots=True)
class AssistantMessage:
    turn_id: int
    delta: str
    text: str
    is_final: bool

    def as_dict(self) -> dict[str, object]:
        return {"type": "assistant", **asdict(self)}


@dataclass(frozen=True, slots=True)
class AssistantCancelledMessage:
    turn_id: int
    reason: str

    def as_dict(self) -> dict[str, object]:
        return {"type": "assistant_cancelled", **asdict(self)}


@dataclass(frozen=True, slots=True)
class AudioFrameMessage:
    turn_id: int
    frame_id: str
    encoding: str
    sample_rate: int
    channels: int
    sample_width: int
    duration_ms: int
    payload: str

    def as_dict(self) -> dict[str, object]:
        return {"type": "audio_frame", **asdict(self)}


@dataclass(frozen=True, slots=True)
class PlaybackStateMessage:
    turn_id: int
    generated_ms: int
    sent_ms: int
    played_ms: int
    generated_frames: int
    sent_frames: int
    played_frames: int
    played_text: str
    interrupted: bool

    def as_dict(self) -> dict[str, object]:
        return {"type": "playback_state", **asdict(self)}


@dataclass(frozen=True, slots=True)
class LatencyMessage:
    turn_id: int
    milestones_ms: Mapping[str, float]
    durations_ms: Mapping[str, float]
    interrupted: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "type": "latency",
            "turn_id": self.turn_id,
            "milestones_ms": dict(self.milestones_ms),
            "durations_ms": dict(self.durations_ms),
            "interrupted": self.interrupted,
        }


@dataclass(frozen=True, slots=True)
class ErrorMessage:
    message: str
    stage: str | None = None
    code: str | None = None
    supported_versions: tuple[int, ...] | None = None

    def as_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {"type": "error"}
        if self.code is not None:
            payload["protocol_version"] = PROTOCOL_VERSION
            payload["code"] = self.code
        if self.stage is not None:
            payload["stage"] = self.stage
        payload["message"] = self.message
        if self.supported_versions is not None:
            payload["supported_versions"] = list(self.supported_versions)
        return payload


@dataclass(frozen=True, slots=True)
class TurnDecisionMessage:
    action: str
    reason: str
    engine: str
    decided_at_ms: int
    is_current: bool
    turn_id: int | None = None

    def as_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "type": "turn_decision",
            "action": self.action,
            "reason": self.reason,
            "engine": self.engine,
            "decided_at_ms": self.decided_at_ms,
            "is_current": self.is_current,
        }
        if self.turn_id is not None:
            payload["turn_id"] = self.turn_id
        return payload


@dataclass(frozen=True, slots=True)
class StoppedMessage:
    processed_frames: int
    audio_duration_ms: int
    peak_probability: float

    def as_dict(self) -> dict[str, object]:
        return {"type": "stopped", **asdict(self)}


@dataclass(frozen=True, slots=True)
class ToolCallMessage:
    turn_id: int
    call_id: str
    name: str
    arguments: Mapping[str, object]

    def as_dict(self) -> dict[str, object]:
        return {
            "type": "tool_call",
            "turn_id": self.turn_id,
            "call_id": self.call_id,
            "name": self.name,
            "arguments": dict(self.arguments),
        }


@dataclass(frozen=True, slots=True)
class ToolResultMessage:
    turn_id: int
    call_id: str
    name: str
    output: str
    is_error: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "type": "tool_result",
            "turn_id": self.turn_id,
            "call_id": self.call_id,
            "name": self.name,
            "output": self.output,
            "is_error": self.is_error,
        }


@dataclass(frozen=True, slots=True)
class TranslationMessage:
    utterance_id: int
    source_lang: str
    target_lang: str
    source_text: str
    translated_text: str
    is_final: bool
    is_pre_translation: bool
    latency_ms: float

    def as_dict(self) -> dict[str, object]:
        return {"type": "translation", **asdict(self)}


ServerMessage: TypeAlias = (
    ReadyMessage
    | LevelMessage
    | VadEventMessage
    | TranscriptMessage
    | TranslationMessage
    | AssistantMessage
    | AssistantCancelledMessage
    | AudioFrameMessage
    | PlaybackStateMessage
    | LatencyMessage
    | TurnDecisionMessage
    | ToolCallMessage
    | ToolResultMessage
    | ErrorMessage
    | StoppedMessage
)


def session_event_to_browser_message(event: SessionEvent) -> ServerMessage | None:
    """Adapt one typed core event to protocol v1 without leaking wire fields upstream."""
    if isinstance(event, AssistantTextEvent):
        return AssistantMessage(event.turn_id, event.delta, event.text, event.is_final)
    if isinstance(event, PlaybackStateEvent):
        return PlaybackStateMessage(
            event.turn_id,
            event.generated_ms,
            event.sent_ms,
            event.played_ms,
            event.generated_frames,
            event.sent_frames,
            event.played_frames,
            event.played_text,
            event.interrupted,
        )
    if isinstance(event, TurnLatencyEvent):
        return LatencyMessage(
            event.turn_id,
            event.milestones_ms,
            event.durations_ms,
            event.interrupted,
        )
    if isinstance(event, SessionErrorEvent):
        return ErrorMessage(message=event.message, stage=event.stage.value)
    if isinstance(event, TurnCancelledEvent):
        return AssistantCancelledMessage(event.turn_id, event.reason)
    if isinstance(event, TurnDecisionEvent):
        return TurnDecisionMessage(
            action=event.action,
            reason=event.reason,
            engine=event.engine,
            decided_at_ms=event.decided_at_ms,
            is_current=event.is_current,
            turn_id=event.turn_id,
        )
    if isinstance(event, ToolCallEvent):
        return ToolCallMessage(
            turn_id=event.turn_id,
            call_id=event.call_id,
            name=event.name,
            arguments=event.arguments,
        )
    if isinstance(event, ToolResultEvent):
        return ToolResultMessage(
            turn_id=event.turn_id,
            call_id=event.call_id,
            name=event.name,
            output=event.output,
            is_error=event.is_error,
        )
    if isinstance(
        event,
        (SessionLifecycleEvent, TurnStateEvent, TurnPolicyRejectedEvent),
    ):
        return None
    raise BrowserServerMessageError(f"unsupported session event: {type(event).__name__}")
