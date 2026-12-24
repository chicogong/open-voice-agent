"""Typed inbound messages for browser protocol v1."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypeAlias

from open_voice_agent.vision import (
    ALLOWED_VISION_MIME_TYPES,
    ALLOWED_VISION_SOURCES,
    MAX_VIDEO_FRAME_BASE64_CHARS,
)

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


@dataclass(frozen=True, slots=True)
class VideoFrameMessage:
    mime_type: str
    data: str
    captured_at_ms: int
    source: str = "screen"
    width: int = 0
    height: int = 0
    signature: str = ""


@dataclass(frozen=True, slots=True)
class ClearVisionMessage:
    pass


@dataclass(frozen=True, slots=True)
class SetVisionDetailMessage:
    detail: str


@dataclass(frozen=True, slots=True)
class TextTurnMessage:
    text: str


@dataclass(frozen=True, slots=True)
class UpdateVadConfigMessage:
    end_silence_ms: int | None = None
    min_barge_in_frames: int | None = None
    interruptible: bool | None = None
    dynamic_silence: dict[str, object] | None = None
    update_dynamic_silence: bool = False


ControlMessage: TypeAlias = (
    StopMessage
    | PlaybackStartedMessage
    | PlaybackAckMessage
    | SetPersonaMessage
    | InterruptMessage
    | SetModeMessage
    | VideoFrameMessage
    | ClearVisionMessage
    | SetVisionDetailMessage
    | TextTurnMessage
    | UpdateVadConfigMessage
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
    if message_type == "video_frame":
        mime_type = _required_text(payload, "mime_type")
        if mime_type not in ALLOWED_VISION_MIME_TYPES:
            raise BrowserProtocolError("invalid_field", f"unsupported vision mime_type: {mime_type}")
        data = _required_text(payload, "data")
        if len(data) > MAX_VIDEO_FRAME_BASE64_CHARS:
            raise BrowserProtocolError(
                "invalid_vision_frame",
                f"video_frame data exceeds {MAX_VIDEO_FRAME_BASE64_CHARS} base64 chars",
            )
        captured_at_ms = _required_int(payload, "captured_at_ms")
        if captured_at_ms < 0:
            raise BrowserProtocolError("invalid_field", "captured_at_ms must be non-negative")
        raw_source = payload.get("source", "screen")
        if not isinstance(raw_source, str) or raw_source not in ALLOWED_VISION_SOURCES:
            raise BrowserProtocolError("invalid_field", "source must be 'screen' or 'camera'")
        width = _optional_non_negative_int(payload, "width")
        height = _optional_non_negative_int(payload, "height")
        raw_sig = payload.get("signature", "")
        if not isinstance(raw_sig, str):
            raise BrowserProtocolError("invalid_field", "signature must be text")
        return VideoFrameMessage(
            mime_type=mime_type,
            data=data,
            captured_at_ms=captured_at_ms,
            source=raw_source,
            width=width,
            height=height,
            signature=raw_sig[:64],
        )
    if message_type == "clear_vision":
        return ClearVisionMessage()
    if message_type == "set_vision_detail":
        detail = _required_text(payload, "detail")
        if detail not in {"low", "high", "auto"}:
            raise BrowserProtocolError("invalid_field", "detail must be 'low', 'high', or 'auto'")
        return SetVisionDetailMessage(detail=detail)
    if message_type == "text_turn":
        text = _required_text(payload, "text").strip()
        if not text:
            raise BrowserProtocolError("invalid_field", "text must not be empty")
        if len(text) > 2000:
            raise BrowserProtocolError("invalid_field", "text must be at most 2000 characters")
        return TextTurnMessage(text=text)
    if message_type == "update_vad_config":
        end_silence_ms: int | None = None
        if "end_silence_ms" in payload and payload["end_silence_ms"] is not None:
            end_silence_ms = _required_int(payload, "end_silence_ms")
            if end_silence_ms < 32:
                raise BrowserProtocolError("invalid_field", "end_silence_ms must be >= 32")
        min_barge_in_frames: int | None = None
        if "min_barge_in_frames" in payload and payload["min_barge_in_frames"] is not None:
            min_barge_in_frames = _required_int(payload, "min_barge_in_frames")
            if min_barge_in_frames < 1:
                raise BrowserProtocolError("invalid_field", "min_barge_in_frames must be >= 1")
        interruptible: bool | None = None
        if "interruptible" in payload and payload["interruptible"] is not None:
            raw_int = payload["interruptible"]
            if not isinstance(raw_int, bool):
                raise BrowserProtocolError("invalid_field", "interruptible must be a boolean")
            interruptible = raw_int
        update_dynamic_silence = "dynamic_silence" in payload
        dynamic_silence: dict[str, object] | None = None
        if update_dynamic_silence and payload["dynamic_silence"] is not None:
            raw_ds = payload["dynamic_silence"]
            if not isinstance(raw_ds, dict):
                raise BrowserProtocolError("invalid_field", "dynamic_silence must be an object or null")
            dynamic_silence = dict(raw_ds)
        return UpdateVadConfigMessage(
            end_silence_ms=end_silence_ms,
            min_barge_in_frames=min_barge_in_frames,
            interruptible=interruptible,
            dynamic_silence=dynamic_silence,
            update_dynamic_silence=update_dynamic_silence,
        )
    raise BrowserProtocolError("unsupported_control", "unsupported control message after initialization")


def _optional_non_negative_int(payload: Mapping[str, object], key: str) -> int:
    value = payload.get(key, 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise BrowserProtocolError("invalid_field", f"{key} must be a non-negative integer")
    return value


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
