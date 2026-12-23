"""Zero-core-dependency WebSocket StreamingInputTTSProvider adapter."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable
from urllib.parse import urlparse

from open_voice_agent.runtime.audio import AudioFrame
from open_voice_agent.runtime.providers import (
    AsyncCloseableProvider,
    CancellationMode,
    ProviderCapabilities,
    ProviderStage,
    StreamingInputTTSProvider,
    StreamingTtsStream,
    WarmableProvider,
)

StreamingTtsProtocol = Literal["json-pcm", "cosyvoice", "cartesia", "elevenlabs"]
_VALID_PROTOCOLS = frozenset({"json-pcm", "cosyvoice", "cartesia", "elevenlabs"})
_VALID_WS_SCHEMES = frozenset({"ws", "wss"})


@dataclass(frozen=True, slots=True)
class StreamingInputTTSConfig:
    """Configuration for a turn-scoped bidirectional WebSocket TTS adapter."""

    url: str
    protocol: StreamingTtsProtocol = "json-pcm"
    sample_rate: int = 24_000
    channels: int = 1
    api_key: str | None = None
    voice: str | None = None
    model: str | None = None
    frame_bytes: int = 1920
    connect_timeout_s: float = 5.0
    headers: tuple[tuple[str, str], ...] = ()
    extra_params: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        parsed = urlparse(self.url)
        if parsed.scheme not in _VALID_WS_SCHEMES or not parsed.netloc:
            raise ValueError("url must use ws or wss scheme with a valid host")
        if self.protocol not in _VALID_PROTOCOLS:
            raise ValueError(f"unsupported streaming TTS protocol: {self.protocol}")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if self.channels <= 0:
            raise ValueError("channels must be positive")
        if self.frame_bytes <= 0 or self.frame_bytes % (2 * self.channels) != 0:
            raise ValueError("frame_bytes must be a positive multiple of PCM16 sample width")
        if self.connect_timeout_s <= 0:
            raise ValueError("connect_timeout_s must be positive")

    def request_headers(self) -> dict[str, str]:
        merged = dict(self.headers)
        if self.api_key:
            if self.protocol == "elevenlabs":
                merged.setdefault("xi-api-key", self.api_key)
            else:
                merged.setdefault("Authorization", f"Bearer {self.api_key}")
        return merged


@dataclass(frozen=True, slots=True)
class WireAudioMessage:
    """Decoded message received from a streaming TTS WebSocket."""

    pcm: bytes = b""
    text: str = ""
    done: bool = False


@runtime_checkable
class StreamingWebSocketConnection(Protocol):
    """Minimal bidirectional WebSocket interface for dependency injection and testing."""

    async def send_json(self, payload: Mapping[str, Any]) -> None:
        """Send a JSON control or text payload."""

    async def receive(self) -> bytes | str | None:
        """Receive next binary PCM frame, JSON text message, or None on EOF."""

    async def close(self) -> None:
        """Close the WebSocket connection idempotently."""


@runtime_checkable
class StreamingWebSocketConnector(Protocol):
    """Factory that opens a turn-scoped WebSocket connection."""

    async def connect(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        timeout_s: float,
    ) -> StreamingWebSocketConnection:
        """Open and return an active streaming WebSocket connection."""


def encode_text_payload(
    config: StreamingInputTTSConfig,
    text: str,
    *,
    round_id: str,
    is_flush: bool = False,
) -> dict[str, Any]:
    """Encode an incremental text chunk or flush command for the target protocol."""
    extras = dict(config.extra_params)
    if config.protocol == "cartesia":
        payload: dict[str, Any] = {
            "context_id": round_id,
            "transcript": text,
            "continue": not is_flush,
            "output_format": {
                "container": "raw",
                "encoding": "pcm_s16le",
                "sample_rate": config.sample_rate,
            },
        }
        if config.model:
            payload["model_id"] = config.model
        if config.voice:
            payload["voice"] = {"mode": "id", "id": config.voice}
        payload.update(extras)
        return payload

    if config.protocol == "elevenlabs":
        payload = {"text": "" if is_flush else text, "flush": is_flush}
        if config.voice:
            payload["voice_id"] = config.voice
        if config.model:
            payload["model_id"] = config.model
        payload.update(extras)
        return payload

    if config.protocol == "cosyvoice":
        action = "finish-task" if is_flush else "continue-task"
        payload = {"action": action, "task_id": round_id}
        if not is_flush:
            payload["text"] = text
        if config.voice:
            payload["voice"] = config.voice
        if config.model:
            payload["model"] = config.model
        payload.update(extras)
        return payload

    # Default generic json-pcm protocol
    if is_flush:
        payload = {"type": "flush", "round_id": round_id}
    else:
        payload = {"type": "text", "round_id": round_id, "text": text}
        if config.voice:
            payload["voice"] = config.voice
        if config.model:
            payload["model"] = config.model
    payload.update(extras)
    return payload


def encode_cancel_payload(config: StreamingInputTTSConfig, *, round_id: str) -> dict[str, Any]:
    """Encode a remote cancellation frame for the target protocol."""
    if config.protocol == "cartesia":
        return {"context_id": round_id, "cancel": True}
    if config.protocol == "cosyvoice":
        return {"action": "cancel-task", "task_id": round_id}
    if config.protocol == "elevenlabs":
        return {"text": "", "cancel": True}
    return {"type": "cancel", "round_id": round_id}


def decode_wire_message(config: StreamingInputTTSConfig, raw: bytes | str) -> WireAudioMessage:
    """Decode a raw binary or JSON WebSocket message into normalized PCM + metadata."""
    if isinstance(raw, bytes):
        return WireAudioMessage(pcm=raw)

    data = json.loads(raw)
    if not isinstance(data, Mapping):
        return WireAudioMessage()

    audio_b64 = data.get("data") if config.protocol == "cartesia" else data.get("audio")
    pcm = b""
    if isinstance(audio_b64, str) and audio_b64:
        pcm = base64.b64decode(audio_b64)

    text_val = data.get("text")
    text = text_val if isinstance(text_val, str) else ""

    if config.protocol == "elevenlabs":
        done = bool(data.get("isFinal"))
    elif config.protocol == "cosyvoice":
        done = data.get("event") in {"task-finished", "task-failed", "task-cancelled"} or bool(data.get("done"))
    else:
        done = bool(data.get("done"))

    return WireAudioMessage(pcm=pcm, text=text, done=done)


class _AiohttpWebSocketConnection:
    def __init__(self, ws: Any) -> None:
        self._ws = ws
        self._closed = False

    async def send_json(self, payload: Mapping[str, Any]) -> None:
        if self._closed:
            return
        await self._ws.send_json(dict(payload))

    async def receive(self) -> bytes | str | None:
        if self._closed:
            return None
        import aiohttp

        msg = await self._ws.receive()
        if msg.type is aiohttp.WSMsgType.BINARY:
            return bytes(msg.data)
        if msg.type is aiohttp.WSMsgType.TEXT:
            return str(msg.data)
        if msg.type in {
            aiohttp.WSMsgType.CLOSE,
            aiohttp.WSMsgType.CLOSING,
            aiohttp.WSMsgType.CLOSED,
            aiohttp.WSMsgType.ERROR,
        }:
            return None
        return None

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self._ws.close()


class _AiohttpWebSocketConnector:
    def __init__(self) -> None:
        self._session: Any = None

    async def warmup(self) -> None:
        if self._session is None or self._session.closed:
            try:
                import aiohttp
            except ImportError as error:
                raise RuntimeError(
                    "Streaming WebSocket TTS requires aiohttp; install open-voice-agent[streaming-tts]"
                ) from error
            self._session = aiohttp.ClientSession()

    async def connect(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        timeout_s: float,
    ) -> StreamingWebSocketConnection:
        await self.warmup()
        assert self._session is not None
        ws = await self._session.ws_connect(url, headers=dict(headers), timeout=timeout_s)
        return _AiohttpWebSocketConnection(ws)

    async def aclose(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None


@dataclass(slots=True)
class _WebSocketStreamingTtsStream(StreamingTtsStream):
    round_id: str
    config: StreamingInputTTSConfig
    connection: StreamingWebSocketConnection
    _cancelled: bool = False
    _closed: bool = False
    _flushed: bool = False
    _sequence: int = 0
    _sent_text_parts: list[str] = field(default_factory=list)
    _pending_text_cursor: int = 0

    async def send_text(self, text: str) -> None:
        if self._cancelled or self._closed or self._flushed:
            return
        if not text:
            return
        self._sent_text_parts.append(text)
        payload = encode_text_payload(self.config, text, round_id=self.round_id, is_flush=False)
        await self.connection.send_json(payload)

    async def flush(self) -> None:
        if self._cancelled or self._closed or self._flushed:
            return
        self._flushed = True
        payload = encode_text_payload(self.config, "", round_id=self.round_id, is_flush=True)
        await self.connection.send_json(payload)

    def _next_frame_text(self, explicit_text: str) -> str:
        full_text = "".join(self._sent_text_parts)
        if explicit_text:
            self._pending_text_cursor = min(len(full_text), self._pending_text_cursor + len(explicit_text))
            return explicit_text
        if self._pending_text_cursor >= len(full_text):
            return ""
        chunk = full_text[self._pending_text_cursor :]
        self._pending_text_cursor = len(full_text)
        return chunk

    def _build_frames(self, pcm: bytes, explicit_text: str) -> list[AudioFrame]:
        if not pcm:
            return []
        frame_bytes = self.config.frame_bytes
        bytes_per_sample = 2 * self.config.channels
        bytes_per_ms = (self.config.sample_rate * bytes_per_sample) / 1000.0
        frames: list[AudioFrame] = []
        for offset in range(0, len(pcm), frame_bytes):
            if self._cancelled:
                return []
            slice_pcm = pcm[offset : offset + frame_bytes]
            self._sequence += 1
            duration_ms = max(1, round(len(slice_pcm) / bytes_per_ms))
            text = self._next_frame_text(explicit_text if offset == 0 else "")
            frames.append(
                AudioFrame(
                    round_id=self.round_id,
                    frame_id=f"{self.round_id}:tts-{self._sequence}",
                    payload=slice_pcm,
                    duration_ms=duration_ms,
                    text=text,
                    sample_rate=self.config.sample_rate,
                    channels=self.config.channels,
                )
            )
        return frames

    async def frames(self) -> AsyncIterator[AudioFrame]:
        while not self._cancelled and not self._closed:
            raw = await self.connection.receive()
            if raw is None or self._cancelled or self._closed:
                return
            decoded = decode_wire_message(self.config, raw)
            for frame in self._build_frames(decoded.pcm, decoded.text):
                if self._cancelled or self._closed:
                    return
                yield frame
            if decoded.done:
                return

    async def cancel(self) -> None:
        if self._cancelled:
            return
        self._cancelled = True
        if not self._closed:
            try:
                await self.connection.send_json(encode_cancel_payload(self.config, round_id=self.round_id))
            except Exception:
                pass
            await self.aclose()

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            await self.connection.close()
        except Exception:
            pass


class WebSocketStreamingTTSProvider(StreamingInputTTSProvider, WarmableProvider, AsyncCloseableProvider):
    """Turn-scoped bidirectional WebSocket TTS adapter implementing StreamingInputTTSProvider."""

    def __init__(
        self,
        config: StreamingInputTTSConfig,
        *,
        connector: StreamingWebSocketConnector | None = None,
    ) -> None:
        self.config = config
        self._connector: StreamingWebSocketConnector = connector or _AiohttpWebSocketConnector()
        self.capabilities = ProviderCapabilities(
            stage=ProviderStage.TTS,
            streaming_input=True,
            streaming_output=True,
            cancellation=CancellationMode.NATIVE,
            warmup=True,
            async_close=True,
            sample_rates=(config.sample_rate,),
        )

    async def warmup(self) -> None:
        warmup_fn = getattr(self._connector, "warmup", None)
        if callable(warmup_fn):
            await warmup_fn()

    async def open_stream(self, *, round_id: str) -> StreamingTtsStream:
        connection = await asyncio.wait_for(
            self._connector.connect(
                self.config.url,
                headers=self.config.request_headers(),
                timeout_s=self.config.connect_timeout_s,
            ),
            timeout=self.config.connect_timeout_s,
        )
        return _WebSocketStreamingTtsStream(
            round_id=round_id,
            config=self.config,
            connection=connection,
        )

    async def aclose(self) -> None:
        close_fn = getattr(self._connector, "aclose", None)
        if callable(close_fn):
            await close_fn()

    async def __aenter__(self) -> WebSocketStreamingTTSProvider:
        await self.warmup()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()
