"""Typed inbound messages for browser protocol v1."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypeAlias

PROTOCOL_VERSION = 1
SUPPORTED_PROTOCOL_VERSIONS = (PROTOCOL_VERSION,)
MIN_SAMPLE_RATE = 8_000
MAX_SAMPLE_RATE = 192_000


class BrowserProtocolError(ValueError):
    """A client-visible browser protocol contract violation."""

    def __init__(self, code: str, message: str, *, supported_versions: tuple[int, ...] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.supported_versions = supported_versions

    def as_message(self) -> dict[str, object]:
        message: dict[str, object] = {
            "type": "error",
            "protocol_version": PROTOCOL_VERSION,
            "code": self.code,
            "message": str(self),
        }
        if self.supported_versions is not None:
            message["supported_versions"] = list(self.supported_versions)
        return message


@dataclass(frozen=True, slots=True)
class HelloMessage:
    protocol_version: int
    sample_rate: int
    channels: int
    sample_width: int
    persona: str | None = None


@dataclass(frozen=True, slots=True)
class StopMessage:
    pass


@dataclass(frozen=True, slots=True)
class PlaybackStartedMessage:
    turn_id: int
    frame_id: str


@dataclass(frozen=True, slots=True)
class PlaybackAckMessage:
    turn_id: int
    frame_id: str


@dataclass(frozen=True, slots=True)
class SetPersonaMessage:
    persona: str


@dataclass(frozen=True, slots=True)
class InterruptMessage:
    pass


@dataclass(frozen=True, slots=True)
class SetModeMessage:
    mode: str
    source_lang: str | None = None
    target_lang: str | None = None


ControlMessage: TypeAlias = (
    StopMessage
    | PlaybackStartedMessage
    | PlaybackAckMessage
    | SetPersonaMessage
    | InterruptMessage
    | SetModeMessage
)


def parse_hello_message(payload: Mapping[str, object]) -> HelloMessage:
    """Validate the first JSON message and negotiate protocol v1."""
    if payload.get("type") != "hello":
        raise BrowserProtocolError("invalid_message", "first message must have type 'hello'")

    version = payload.get("protocol_version")
    if isinstance(version, bool) or not isinstance(version, int) or version not in SUPPORTED_PROTOCOL_VERSIONS:
        raise BrowserProtocolError(
            "unsupported_protocol_version",
            f"unsupported protocol version: {version!r}",
            supported_versions=SUPPORTED_PROTOCOL_VERSIONS,
        )

    sample_rate = _required_int(payload, "sample_rate")
    channels = _required_int(payload, "channels")
    sample_width = _required_int(payload, "sample_width")
    if not MIN_SAMPLE_RATE <= sample_rate <= MAX_SAMPLE_RATE:
        raise BrowserProtocolError(
            "invalid_audio_format",
            f"sample_rate must be between {MIN_SAMPLE_RATE} and {MAX_SAMPLE_RATE}",
        )
    if channels not in {1, 2}:
        raise BrowserProtocolError("invalid_audio_format", "channels must be 1 or 2")
    if sample_width != 2:
        raise BrowserProtocolError("invalid_audio_format", "only little-endian PCM16 is supported")
    raw_persona = payload.get("persona")
    persona: str | None = None
    if raw_persona is not None:
        if not isinstance(raw_persona, str) or not raw_persona.strip():
            raise BrowserProtocolError("invalid_field", "persona must be non-empty text")
        persona = raw_persona.strip()
    return HelloMessage(version, sample_rate, channels, sample_width, persona=persona)


def parse_control_message(payload: Mapping[str, object]) -> ControlMessage:
    """Validate a JSON control message after the audio stream starts."""
    message_type = payload.get("type")
    if message_type == "stop":
        return StopMessage()
    if message_type == "playback_started":
        return PlaybackStartedMessage(
            turn_id=_required_int(payload, "turn_id"),
            frame_id=_required_text(payload, "frame_id"),
        )
    if message_type == "playback_ack":
        return PlaybackAckMessage(
            turn_id=_required_int(payload, "turn_id"),
            frame_id=_required_text(payload, "frame_id"),
        )
    if message_type == "set_persona":
        return SetPersonaMessage(persona=_required_text(payload, "persona"))
    if message_type == "interrupt":
        return InterruptMessage()
    if message_type == "set_mode":
        mode = _required_text(payload, "mode")
        if mode not in {"conversation", "interpreter"}:
            raise BrowserProtocolError("invalid_field", "mode must be 'conversation' or 'interpreter'")
        src = payload.get("source_lang")
        dst = payload.get("target_lang")
        source_lang = src.strip() if isinstance(src, str) and src.strip() else None
        target_lang = dst.strip() if isinstance(dst, str) and dst.strip() else None
        return SetModeMessage(mode=mode, source_lang=source_lang, target_lang=target_lang)
    raise BrowserProtocolError("unsupported_control", "unsupported control message after initialization")


def _required_int(payload: Mapping[str, object], key: str) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise BrowserProtocolError("invalid_field", f"{key} must be an integer")
    return value


def _required_text(payload: Mapping[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise BrowserProtocolError("invalid_field", f"{key} must be non-empty text")
    return value
