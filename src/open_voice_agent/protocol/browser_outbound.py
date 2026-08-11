"""Typed server-to-browser messages for browser protocol v1."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Protocol, TypeAlias, cast

from open_voice_agent.protocol.browser import PROTOCOL_VERSION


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

    def as_dict(self) -> dict[str, object]:
        return {
            "type": "ready",
            "protocol_version": PROTOCOL_VERSION,
            "input": asdict(self.input),
            "vad": asdict(self.vad),
            "asr": asdict(self.asr),
            "llm": asdict(self.llm),
            "tts": asdict(self.tts),
        }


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
class StoppedMessage:
    processed_frames: int
    audio_duration_ms: int
    peak_probability: float

    def as_dict(self) -> dict[str, object]:
        return {"type": "stopped", **asdict(self)}


ServerMessage: TypeAlias = (
    ReadyMessage
    | LevelMessage
    | VadEventMessage
    | TranscriptMessage
    | AssistantMessage
    | AssistantCancelledMessage
    | AudioFrameMessage
    | PlaybackStateMessage
    | LatencyMessage
    | ErrorMessage
    | StoppedMessage
)


def session_event_to_browser_message(payload: Mapping[str, object]) -> ServerMessage:
    """Validate and adapt a transport-neutral AgentSession event to protocol v1."""
    message_type = payload.get("type")
    try:
        if message_type == "assistant":
            return AssistantMessage(
                turn_id=_int(payload, "turn_id"),
                delta=_text(payload, "delta", allow_empty=True),
                text=_text(payload, "text", allow_empty=True),
                is_final=_bool(payload, "is_final"),
            )
        if message_type == "playback_state":
            return PlaybackStateMessage(
                turn_id=_int(payload, "turn_id"),
                generated_ms=_int(payload, "generated_ms"),
                sent_ms=_int(payload, "sent_ms"),
                played_ms=_int(payload, "played_ms"),
                generated_frames=_int(payload, "generated_frames"),
                sent_frames=_int(payload, "sent_frames"),
                played_frames=_int(payload, "played_frames"),
                played_text=_text(payload, "played_text", allow_empty=True),
                interrupted=_bool(payload, "interrupted"),
            )
        if message_type == "latency":
            return LatencyMessage(
                turn_id=_int(payload, "turn_id"),
                milestones_ms=_float_mapping(payload, "milestones_ms"),
                durations_ms=_float_mapping(payload, "durations_ms"),
                interrupted=_bool(payload, "interrupted"),
            )
        if message_type == "error":
            return ErrorMessage(
                stage=_text(payload, "stage"),
                message=_text(payload, "message"),
            )
    except (KeyError, TypeError, ValueError) as error:
        raise BrowserServerMessageError(
            f"invalid {message_type!r} session event: {error}"
        ) from error
    raise BrowserServerMessageError(f"unsupported session event type: {message_type!r}")


def _int(payload: Mapping[str, object], key: str) -> int:
    value = payload[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{key} must be an integer")
    return value


def _bool(payload: Mapping[str, object], key: str) -> bool:
    value = payload[key]
    if not isinstance(value, bool):
        raise TypeError(f"{key} must be a boolean")
    return value


def _text(payload: Mapping[str, object], key: str, *, allow_empty: bool = False) -> str:
    value = payload[key]
    if not isinstance(value, str) or (not value and not allow_empty):
        raise TypeError(f"{key} must be text")
    return value


def _float_mapping(payload: Mapping[str, object], key: str) -> Mapping[str, float]:
    value = payload[key]
    if not isinstance(value, Mapping):
        raise TypeError(f"{key} must be an object")
    result: dict[str, float] = {}
    for name, item in cast(Mapping[object, object], value).items():
        if not isinstance(name, str) or isinstance(item, bool) or not isinstance(item, (int, float)):
            raise TypeError(f"{key} must map text keys to numbers")
        result[name] = float(item)
    return result
