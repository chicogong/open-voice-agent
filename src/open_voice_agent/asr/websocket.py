"""Generic bidirectional WebSocket streaming ASR provider.

Supports two wire profiles without adding core runtime dependencies:
1. ``openai-realtime`` (default): Standard OpenAI Realtime Transcription API
   (``/v1/realtime?intent=transcription``) using JSON base64 PCM16LE audio
   append/commit events.
2. ``json-pcm``: Low-overhead binary profile (``/ws/asr``) sending raw PCM16LE
   binary WebSocket frames with JSON ``end`` / ``reset`` control frames and
   ``utterance_id`` correlation.
"""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable
from urllib.parse import urlsplit

from open_voice_agent.asr.model import AsyncStreamingAsr, TranscriptUpdate
from open_voice_agent.runtime.providers import (
    CancellationMode,
    ProviderCapabilities,
    ProviderStage,
)
from open_voice_agent.vad.frame import PCM_SAMPLE_RATE, PcmFrame

StreamingAsrProtocol = Literal["openai-realtime", "json-pcm"]


@dataclass(frozen=True, slots=True)
class StreamingAsrConfig:
    """Configuration for ``WebSocketStreamingAsrProvider``."""

    url: str
    protocol: StreamingAsrProtocol = "openai-realtime"
    model: str | None = None
    language: str | None = None
    api_key: str | None = None
    sample_rate: int = PCM_SAMPLE_RATE
    connect_timeout_s: float = 15.0
    finish_timeout_s: float = 8.0
    extra_headers: tuple[tuple[str, str], ...] = ()
    require_final: bool = False
    require_reset_ack: bool = False

    def __post_init__(self) -> None:
        parsed = urlsplit(self.url)
        if parsed.scheme not in {"ws", "wss"} or not parsed.netloc:
            raise ValueError("url must be an absolute ws:// or wss:// URL")
        if self.protocol not in {"openai-realtime", "json-pcm"}:
            raise ValueError(f"unsupported streaming ASR protocol: {self.protocol}")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if self.connect_timeout_s <= 0 or self.finish_timeout_s <= 0:
            raise ValueError("timeouts must be positive")


@runtime_checkable
class WebSocketClientLike(Protocol):
    """Minimal WebSocket interface for dependency injection and testing."""

    async def send_text(self, payload: str) -> None: ...
    async def send_bytes(self, payload: bytes) -> None: ...
    async def receive(self) -> tuple[Literal["text", "binary", "close"], str | bytes]: ...
    async def close(self) -> None: ...


WebSocketConnector = Callable[[str, dict[str, str], float], Awaitable[WebSocketClientLike]]


class _AiohttpWebSocketAdapter:
    """Thin adapter wrapping an ``aiohttp.ClientWebSocketResponse``."""

    def __init__(self, ws: Any, session: Any) -> None:
        self._ws = ws
        self._session = session
        self._closed = False

    async def send_text(self, payload: str) -> None:
        await self._ws.send_str(payload)

    async def send_bytes(self, payload: bytes) -> None:
        await self._ws.send_bytes(payload)

    async def receive(self) -> tuple[Literal["text", "binary", "close"], str | bytes]:
        from aiohttp import WSMsgType

        msg = await self._ws.receive()
        if msg.type is WSMsgType.TEXT:
            return ("text", str(msg.data))
        if msg.type is WSMsgType.BINARY:
            return ("binary", bytes(msg.data))
        return ("close", b"")

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if not self._ws.closed:
                await self._ws.close()
        finally:
            if not self._session.closed:
                await self._session.close()


async def _default_aiohttp_connect(
    url: str,
    headers: dict[str, str],
    timeout_s: float,
) -> WebSocketClientLike:
    try:
        import aiohttp
    except ImportError as error:
        raise RuntimeError(
            "install the 'browser' extra (aiohttp) to use WebSocketStreamingAsrProvider"
        ) from error

    timeout = aiohttp.ClientTimeout(total=None, sock_connect=timeout_s)
    session = aiohttp.ClientSession(timeout=timeout)
    try:
        ws = await session.ws_connect(url, headers=headers, heartbeat=20.0)
    except BaseException:
        await session.close()
        raise
    return _AiohttpWebSocketAdapter(ws, session)


def build_openai_session_update(config: StreamingAsrConfig) -> dict[str, Any]:
    """Build the initial ``transcription_session.update`` payload."""
    transcription: dict[str, Any] = {}
    if config.model:
        transcription["model"] = config.model
    if config.language:
        transcription["language"] = config.language
    session: dict[str, Any] = {
        "input_audio_format": "pcm16",
        "turn_detection": None,
    }
    if transcription:
        session["input_audio_transcription"] = transcription
    return {"type": "transcription_session.update", "session": session}


def parse_ws_asr_event(
    protocol: StreamingAsrProtocol,
    payload: Mapping[str, Any],
    *,
    expected_utterance_id: int | None = None,
) -> tuple[TranscriptUpdate | None, bool, str | None]:
    """Decode one server JSON event into ``(update, is_delta_append, error_message)``.

    ``is_delta_append`` is ``True`` for OpenAI Realtime ``.delta`` chunks that
    should be appended to accumulated utterance text rather than replacing it.
    """
    msg_type = payload.get("type")
    if not isinstance(msg_type, str):
        return None, False, None

    if msg_type == "error":
        err = payload.get("error")
        if isinstance(err, dict):
            detail = str(err.get("message") or err)
        else:
            detail = str(payload.get("message") or err or "streaming ASR error")
        return None, False, detail

    if protocol == "openai-realtime":
        if msg_type == "conversation.item.input_audio_transcription.delta":
            delta = payload.get("delta")
            if isinstance(delta, str) and delta:
                return TranscriptUpdate(text=delta, is_final=False), True, None
            return None, False, None
        if msg_type == "conversation.item.input_audio_transcription.completed":
            transcript = payload.get("transcript")
            text = transcript.strip() if isinstance(transcript, str) else ""
            return TranscriptUpdate(text=text, is_final=True), False, None
        if msg_type == "conversation.item.input_audio_transcription.failed":
            err = payload.get("error")
            detail = str(err.get("message", err)) if isinstance(err, dict) else str(err or "transcription failed")
            return None, False, detail
        return None, False, None

    # json-pcm binary profile
    if expected_utterance_id is not None:
        raw_uid = payload.get("utterance_id")
        if isinstance(raw_uid, int) and not isinstance(raw_uid, bool) and raw_uid != expected_utterance_id:
            return None, False, None

    if msg_type == "partial":
        text_val = payload.get("text")
        if isinstance(text_val, str) and text_val.strip():
            return TranscriptUpdate(text=text_val.strip(), is_final=False), False, None
        return None, False, None
    if msg_type == "final":
        text_val = payload.get("text")
        text = text_val.strip() if isinstance(text_val, str) else ""
        return TranscriptUpdate(text=text, is_final=True), False, None
    return None, False, None


class WebSocketStreamingAsrStream:
    """Single-utterance async WebSocket ASR stream with background event receiver."""

    def __init__(
        self,
        config: StreamingAsrConfig,
        ws: WebSocketClientLike,
    ) -> None:
        self._config = config
        self._ws = ws
        self._utterance_id = 1
        self._last_text = ""
        self._ended = False
        self._closed = False
        self._error: str | None = None
        self._partial_queue: asyncio.Queue[TranscriptUpdate] = asyncio.Queue()
        self._final_queue: asyncio.Queue[TranscriptUpdate | None] = asyncio.Queue()
        self._reset_ready = asyncio.Event()
        self._reset_ready.set()
        self._reader_task: asyncio.Task[None] = asyncio.create_task(self._read_loop())

    async def _read_loop(self) -> None:
        try:
            while not self._closed:
                kind, raw = await self._ws.receive()
                if kind == "close":
                    break
                if kind != "text" or not isinstance(raw, str):
                    continue
                try:
                    payload = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, dict):
                    continue
                if not self._reset_ready.is_set():
                    if payload.get("type") == "reset_ok":
                        self._reset_ready.set()
                    continue
                update, is_delta, err = parse_ws_asr_event(
                    self._config.protocol,
                    payload,
                    expected_utterance_id=self._utterance_id,
                )
                if err is not None:
                    self._error = err
                    await self._final_queue.put(None)
                    return
                if update is None:
                    continue
                if update.is_final:
                    final_text = update.text if self._config.require_final else update.text or self._last_text
                    self._last_text = final_text
                    await self._final_queue.put(TranscriptUpdate(text=final_text, is_final=True))
                else:
                    merged = (self._last_text + update.text) if is_delta else update.text
                    if merged and merged != self._last_text:
                        self._last_text = merged
                        await self._partial_queue.put(TranscriptUpdate(text=merged, is_final=False))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._error = str(exc)
        finally:
            await self._final_queue.put(None)

    def _raise_if_error(self) -> None:
        if self._error is not None:
            raise RuntimeError(f"WebSocket streaming ASR error: {self._error}")

    async def send_audio(self, frame: PcmFrame) -> TranscriptUpdate | None:
        if self._ended:
            raise RuntimeError("cannot send audio after finish; call reset first")
        self._raise_if_error()

        if self._config.protocol == "openai-realtime":
            msg = {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(frame.data).decode("ascii"),
            }
            await self._ws.send_text(json.dumps(msg))
        else:
            await self._ws.send_bytes(frame.data)

        # Yield once so any already-arrived partial frame from the reader loop is drained.
        await asyncio.sleep(0)
        self._raise_if_error()
        latest: TranscriptUpdate | None = None
        while not self._partial_queue.empty():
            latest = self._partial_queue.get_nowait()
        return latest

    async def finish(self) -> TranscriptUpdate | None:
        if self._ended:
            return None
        self._ended = True
        self._raise_if_error()

        if self._config.protocol == "openai-realtime":
            await self._ws.send_text(json.dumps({"type": "input_audio_buffer.commit"}))
        else:
            await self._ws.send_text(json.dumps({"type": "end", "utterance_id": self._utterance_id}))

        try:
            final_update = await asyncio.wait_for(
                self._final_queue.get(),
                timeout=self._config.finish_timeout_s,
            )
        except (TimeoutError, asyncio.TimeoutError):
            self._raise_if_error()
            if self._config.require_final:
                raise RuntimeError("Missing confirmed ASR final") from None
            return TranscriptUpdate(text=self._last_text, is_final=True)

        self._raise_if_error()
        if final_update is None:
            if self._config.require_final:
                raise RuntimeError("Missing confirmed ASR final")
            return TranscriptUpdate(text=self._last_text, is_final=True)
        return final_update

    async def reset(self) -> None:
        self._utterance_id += 1
        self._last_text = ""
        self._ended = False
        while not self._partial_queue.empty():
            self._partial_queue.get_nowait()
        while not self._final_queue.empty():
            self._final_queue.get_nowait()
        if self._closed:
            return
        if self._config.protocol == "openai-realtime":
            await self._ws.send_text(json.dumps({"type": "input_audio_buffer.clear"}))
        else:
            if self._config.require_reset_ack:
                self._reset_ready.clear()
            await self._ws.send_text(json.dumps({"type": "reset", "utterance_id": self._utterance_id}))
            if self._config.require_reset_ack:
                await asyncio.wait_for(self._reset_ready.wait(), timeout=self._config.finish_timeout_s)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if not self._reader_task.done():
            self._reader_task.cancel()
            try:
                await self._reader_task
            except asyncio.CancelledError:
                pass
        await self._ws.close()


class WebSocketStreamingAsrProvider:
    """Async streaming ASR provider speaking ``openai-realtime`` or ``json-pcm`` over WebSocket."""

    capabilities = ProviderCapabilities(
        stage=ProviderStage.ASR,
        streaming_input=True,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
        languages=("zh", "en"),
        sample_rates=(PCM_SAMPLE_RATE,),
    )

    def __init__(
        self,
        config: StreamingAsrConfig,
        *,
        connector: WebSocketConnector | None = None,
    ) -> None:
        self.config = config
        self._connector = connector or _default_aiohttp_connect

    def _build_headers(self) -> dict[str, str]:
        headers = dict(self.config.extra_headers)
        if self.config.api_key:
            headers.setdefault("Authorization", f"Bearer {self.config.api_key}")
        if self.config.protocol == "openai-realtime":
            headers.setdefault("OpenAI-Beta", "realtime=v1")
        return headers

    async def open_stream(self) -> AsyncStreamingAsr:
        ws = await self._connector(
            self.config.url,
            self._build_headers(),
            self.config.connect_timeout_s,
        )
        if self.config.protocol == "openai-realtime":
            await ws.send_text(json.dumps(build_openai_session_update(self.config)))
        return WebSocketStreamingAsrStream(self.config, ws)

    async def aclose(self) -> None:
        return None
