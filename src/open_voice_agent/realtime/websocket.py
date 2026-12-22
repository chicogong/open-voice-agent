"""Zero-core-dependency bidirectional WebSocket RealtimeSpeechProvider (OpenAI Realtime & Gemini Live)."""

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
    RealtimeSpeechProvider,
    RealtimeSpeechStream,
    WarmableProvider,
)

RealtimeProtocol = Literal["openai-realtime", "gemini-live"]
_VALID_PROTOCOLS = frozenset({"openai-realtime", "gemini-live"})
_VALID_WS_SCHEMES = frozenset({"ws", "wss"})


@dataclass(frozen=True, slots=True)
class RealtimeSpeechConfig:
    """Configuration for a native speech-to-speech (S2S) WebSocket session."""

    url: str
    protocol: RealtimeProtocol = "openai-realtime"
    model: str | None = None
    voice: str | None = None
    api_key: str | None = None
    input_sample_rate: int = 16_000
    output_sample_rate: int = 24_000
    channels: int = 1
    frame_bytes: int = 1920
    connect_timeout_s: float = 5.0
    system_instructions: str | None = None
    headers: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        parsed = urlparse(self.url)
        if parsed.scheme not in _VALID_WS_SCHEMES or not parsed.netloc:
            raise ValueError("url must use ws or wss scheme with a valid host")
        if self.protocol not in _VALID_PROTOCOLS:
            raise ValueError(f"unsupported realtime protocol: {self.protocol}")
        if self.input_sample_rate <= 0 or self.output_sample_rate <= 0:
            raise ValueError("sample rates must be positive")
        if self.channels <= 0:
            raise ValueError("channels must be positive")
        if self.frame_bytes <= 0 or self.frame_bytes % (2 * self.channels) != 0:
            raise ValueError("frame_bytes must be a positive multiple of PCM16 sample width")
        if self.connect_timeout_s <= 0:
            raise ValueError("connect_timeout_s must be positive")

    def request_headers(self) -> dict[str, str]:
        merged = dict(self.headers)
        if self.api_key:
            if self.protocol == "openai-realtime":
                merged.setdefault("Authorization", f"Bearer {self.api_key}")
                merged.setdefault("OpenAI-Beta", "realtime=v1")
            else:
                merged.setdefault("x-goog-api-key", self.api_key)
        return merged


@dataclass(frozen=True, slots=True)
class RealtimeWireEvent:
    """Normalized server event decoded from a native S2S WebSocket."""

    pcm: bytes = b""
    text: str = ""
    done: bool = False
    interrupted: bool = False


@runtime_checkable
class RealtimeWebSocketConnection(Protocol):
    """Minimal bidirectional WebSocket interface for dependency injection and testing."""

    async def send_json(self, payload: Mapping[str, Any]) -> None:
        """Send one JSON protocol frame."""

    async def receive(self) -> bytes | str | None:
        """Receive the next raw binary or JSON text frame, or None on EOF."""

    async def close(self) -> None:
        """Close the underlying WebSocket idempotently."""


@runtime_checkable
class RealtimeWebSocketConnector(Protocol):
    """Factory opening a session-scoped bidirectional S2S WebSocket."""

    async def connect(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        timeout_s: float,
    ) -> RealtimeWebSocketConnection:
        """Open and return an active WebSocket connection."""


def encode_realtime_session_init(config: RealtimeSpeechConfig) -> dict[str, Any]:
    """Encode the initial session handshake payload for OpenAI Realtime or Gemini Live."""
    if config.protocol == "gemini-live":
        gen_cfg: dict[str, Any] = {"responseModalities": ["AUDIO"]}
        if config.voice:
            gen_cfg["speechConfig"] = {
                "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": config.voice}}
            }
        setup: dict[str, Any] = {
            "model": config.model or "models/gemini-2.5-flash-native-audio-preview",
            "generationConfig": gen_cfg,
        }
        if config.system_instructions:
            setup["systemInstruction"] = {"parts": [{"text": config.system_instructions}]}
        return {"setup": setup}

    session: dict[str, Any] = {
        "modalities": ["audio", "text"],
        "input_audio_format": "pcm16",
        "output_audio_format": "pcm16",
    }
    if config.voice:
        session["voice"] = config.voice
    if config.system_instructions:
        session["instructions"] = config.system_instructions
    return {"type": "session.update", "session": session}


def encode_realtime_audio_append(config: RealtimeSpeechConfig, pcm: bytes) -> dict[str, Any]:
    """Encode an incremental user PCM16LE audio chunk."""
    b64 = base64.b64encode(pcm).decode("ascii")
    if config.protocol == "gemini-live":
        return {
            "realtimeInput": {
                "mediaChunks": [
                    {
                        "mimeType": f"audio/pcm;rate={config.input_sample_rate}",
                        "data": b64,
                    }
                ]
            }
        }
    return {"type": "input_audio_buffer.append", "audio": b64}


def encode_realtime_commit(config: RealtimeSpeechConfig) -> tuple[dict[str, Any], ...]:
    """Encode end-of-user-turn commit frame(s)."""
    if config.protocol == "gemini-live":
        return ({"clientContent": {"turnComplete": True}},)
    return (
        {"type": "input_audio_buffer.commit"},
        {"type": "response.create"},
    )


def encode_realtime_cancel(config: RealtimeSpeechConfig) -> dict[str, Any]:
    """Encode a native assistant audio cancellation frame for barge-in."""
    if config.protocol == "gemini-live":
        return {"clientContent": {"interrupted": True}}
    return {"type": "response.cancel"}


def decode_realtime_wire_message(config: RealtimeSpeechConfig, raw: bytes | str) -> RealtimeWireEvent:
    """Decode a raw binary or JSON WebSocket frame from OpenAI Realtime or Gemini Live."""
    if isinstance(raw, bytes):
        return RealtimeWireEvent(pcm=raw)

    data = json.loads(raw)
    if not isinstance(data, Mapping):
        return RealtimeWireEvent()

    if config.protocol == "gemini-live":
        server_content = data.get("serverContent")
        if not isinstance(server_content, Mapping):
            return RealtimeWireEvent()
        pcm_parts: list[bytes] = []
        text_parts: list[str] = []
        model_turn = server_content.get("modelTurn")
        if isinstance(model_turn, Mapping):
            parts = model_turn.get("parts")
            if isinstance(parts, list):
                for part in parts:
                    if not isinstance(part, Mapping):
                        continue
                    inline = part.get("inlineData")
                    if isinstance(inline, Mapping):
                        b64 = inline.get("data")
                        if isinstance(b64, str) and b64:
                            pcm_parts.append(base64.b64decode(b64))
                    txt = part.get("text")
                    if isinstance(txt, str) and txt:
                        text_parts.append(txt)
        out_tx = server_content.get("outputTranscription")
        if isinstance(out_tx, Mapping):
            txt = out_tx.get("text")
            if isinstance(txt, str) and txt:
                text_parts.append(txt)
        interrupted = bool(server_content.get("interrupted"))
        done = bool(server_content.get("turnComplete")) or interrupted
        return RealtimeWireEvent(
            pcm=b"".join(pcm_parts),
            text="".join(text_parts),
            done=done,
            interrupted=interrupted,
        )

    event_type = data.get("type")
    if event_type == "response.audio.delta":
        delta = data.get("delta")
        pcm = base64.b64decode(delta) if isinstance(delta, str) and delta else b""
        return RealtimeWireEvent(pcm=pcm)
    if event_type in {"response.audio_transcript.delta", "response.text.delta"}:
        delta = data.get("delta")
        return RealtimeWireEvent(text=delta if isinstance(delta, str) else "")
    if event_type == "response.cancelled":
        return RealtimeWireEvent(done=True, interrupted=True)
    if event_type in {"response.done", "response.audio.done"}:
        return RealtimeWireEvent(done=True)
    return RealtimeWireEvent()


class _AiohttpRealtimeConnection:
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


class _AiohttpRealtimeConnector:
    def __init__(self) -> None:
        self._session: Any = None

    async def warmup(self) -> None:
        if self._session is None or self._session.closed:
            try:
                import aiohttp
            except ImportError as error:
                raise RuntimeError(
                    "Realtime WebSocket speech requires aiohttp; install open-voice-agent[streaming-tts]"
                ) from error
            self._session = aiohttp.ClientSession()

    async def connect(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        timeout_s: float,
    ) -> RealtimeWebSocketConnection:
        await self.warmup()
        assert self._session is not None
        ws = await self._session.ws_connect(url, headers=dict(headers), timeout=timeout_s)
        return _AiohttpRealtimeConnection(ws)

    async def aclose(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None


@dataclass(slots=True)
class _WebSocketRealtimeSpeechStream(RealtimeSpeechStream):
    session_id: str
    config: RealtimeSpeechConfig
    connection: RealtimeWebSocketConnection
    _cancelled: bool = False
    _closed: bool = False
    _sequence: int = 0
    _pending_text: list[str] = field(default_factory=list)

    async def send_audio(self, pcm: bytes) -> None:
        if self._cancelled or self._closed or not pcm:
            return
        await self.connection.send_json(encode_realtime_audio_append(self.config, pcm))

    async def commit(self) -> None:
        if self._cancelled or self._closed:
            return
        for payload in encode_realtime_commit(self.config):
            await self.connection.send_json(payload)

    def _build_frames(self, pcm: bytes, text: str) -> list[AudioFrame]:
        if text:
            self._pending_text.append(text)
        if not pcm:
            return []
        frame_bytes = self.config.frame_bytes
        bytes_per_sample = 2 * self.config.channels
        bytes_per_ms = (self.config.output_sample_rate * bytes_per_sample) / 1000.0
        merged_text = "".join(self._pending_text)
        self._pending_text.clear()
        frames: list[AudioFrame] = []
        for offset in range(0, len(pcm), frame_bytes):
            if self._cancelled:
                return []
            slice_pcm = pcm[offset : offset + frame_bytes]
            self._sequence += 1
            duration_ms = max(1, round(len(slice_pcm) / bytes_per_ms))
            frames.append(
                AudioFrame(
                    round_id=self.session_id,
                    frame_id=f"{self.session_id}:s2s-{self._sequence}",
                    payload=slice_pcm,
                    duration_ms=duration_ms,
                    text=merged_text if offset == 0 else "",
                    sample_rate=self.config.output_sample_rate,
                    channels=self.config.channels,
                )
            )
        return frames

    async def frames(self) -> AsyncIterator[AudioFrame]:
        while not self._cancelled and not self._closed:
            raw = await self.connection.receive()
            if raw is None or self._cancelled or self._closed:
                return
            event = decode_realtime_wire_message(self.config, raw)
            for frame in self._build_frames(event.pcm, event.text):
                if self._cancelled or self._closed:
                    return
                yield frame
            if event.done:
                return

    async def cancel(self) -> None:
        if self._cancelled:
            return
        self._cancelled = True
        if not self._closed:
            try:
                await self.connection.send_json(encode_realtime_cancel(self.config))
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


class WebSocketRealtimeSpeechProvider(RealtimeSpeechProvider, WarmableProvider, AsyncCloseableProvider):
    """Minimal native speech-to-speech provider for OpenAI Realtime & Gemini Live."""

    def __init__(
        self,
        config: RealtimeSpeechConfig,
        *,
        connector: RealtimeWebSocketConnector | None = None,
    ) -> None:
        self.config = config
        self._connector: RealtimeWebSocketConnector = connector or _AiohttpRealtimeConnector()
        self.capabilities = ProviderCapabilities(
            stage=ProviderStage.REALTIME,
            streaming_input=True,
            streaming_output=True,
            cancellation=CancellationMode.NATIVE,
            warmup=True,
            async_close=True,
            sample_rates=(config.output_sample_rate,),
        )

    async def warmup(self) -> None:
        warmup_fn = getattr(self._connector, "warmup", None)
        if callable(warmup_fn):
            await warmup_fn()

    async def open_session(self, *, session_id: str) -> RealtimeSpeechStream:
        connection = await asyncio.wait_for(
            self._connector.connect(
                self.config.url,
                headers=self.config.request_headers(),
                timeout_s=self.config.connect_timeout_s,
            ),
            timeout=self.config.connect_timeout_s,
        )
        await connection.send_json(encode_realtime_session_init(self.config))
        return _WebSocketRealtimeSpeechStream(
            session_id=session_id,
            config=self.config,
            connection=connection,
        )

    async def aclose(self) -> None:
        close_fn = getattr(self._connector, "aclose", None)
        if callable(close_fn):
            await close_fn()
