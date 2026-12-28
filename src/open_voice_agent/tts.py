"""Streaming WebSocket TTS client (CosyVoice3 /v1/audio/stream)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import aiohttp

logger = logging.getLogger(__name__)
_STOP_EVENTS = frozenset({"task-finished", "task-failed", "task-cancelled"})


class Pcm16Aligner:
    """Keep PCM16LE output even-sized; holds an odd trailing byte for the next chunk."""

    def __init__(self) -> None:
        self._carry = b""

    def push(self, chunk: bytes) -> bytes:
        data = self._carry + chunk
        if len(data) & 1:
            self._carry = data[-1:]
            return data[:-1]
        self._carry = b""
        return data

    def flush(self) -> bytes:
        self._carry = b""
        return b""


class StreamingTts:
    """Bi-directional WebSocket TTS client yielding 24 kHz PCM16LE chunks with pre-warmed socket."""

    def __init__(self, url: str, *, voice: str = "", sample_rate: int = 24_000) -> None:
        self._url, self._voice, self.sample_rate = url, voice, sample_rate
        self._session: aiohttp.ClientSession | None = None
        self._idle_ws: aiohttp.ClientWebSocketResponse | None = None
        self._warmup_task: asyncio.Task[None] | None = None
        self._warm_lock = asyncio.Lock()
        self.last_failed_sentences: list[dict[str, Any]] = []

    @property
    def voice(self) -> str:
        return self._voice

    def set_voice(self, voice: str) -> None:
        self._voice = voice.strip()

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def warmup(self) -> None:
        """Open a standby TTS WebSocket ahead of the next turn."""
        async with self._warm_lock:
            if self._idle_ws is not None and not self._idle_ws.closed:
                return
            try:
                self._idle_ws = await (await self._ensure_session()).ws_connect(self._url, heartbeat=20.0)
            except (aiohttp.ClientError, OSError, TimeoutError) as exc:
                logger.debug("TTS warmup failed: %s", exc)
                self._idle_ws = None

    async def _take_ws(self) -> tuple[aiohttp.ClientWebSocketResponse, bool]:
        async with self._warm_lock:
            ws, self._idle_ws = self._idle_ws, None
        if ws is not None and not ws.closed:
            return ws, True
        return await (await self._ensure_session()).ws_connect(self._url, heartbeat=20.0), False

    def _schedule_warmup(self) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._warmup_task is None or self._warmup_task.done():
            self._warmup_task = loop.create_task(self.warmup())

    async def _drain_ws(
        self, ws: aiohttp.ClientWebSocketResponse, *, raise_on_early_close: bool
    ) -> AsyncIterator[bytes]:
        aligner = Pcm16Aligner()
        yielded = False
        async for msg in ws:
            if msg.type is aiohttp.WSMsgType.BINARY and msg.data:
                if aligned := aligner.push(bytes(msg.data)):
                    yielded = True
                    yield aligned
            elif msg.type is aiohttp.WSMsgType.TEXT:
                try:
                    data = json.loads(msg.data)
                except json.JSONDecodeError:
                    continue
                if isinstance(b64 := data.get("audio"), str) and b64:
                    try:
                        raw_audio = base64.b64decode(b64)
                    except (ValueError, TypeError):
                        continue
                    if aligned := aligner.push(raw_audio):
                        yielded = True
                        yield aligned
                if data.get("event") == "sentence-failed":
                    err_msg = str(data.get("message") or data.get("error") or "sentence synthesis failed")
                    text_idx = data.get("text_idx")
                    self.last_failed_sentences.append({"text_idx": text_idx, "error": err_msg})
                    logger.warning("TTS sentence failed (text_idx=%s): %s", text_idx, err_msg)
                    continue
                if data.get("event") in _STOP_EVENTS or data.get("done"):
                    if data.get("event") == "task-failed":
                        err_msg = str(data.get("message") or data)
                        self.last_failed_sentences.append({"text_idx": data.get("text_idx"), "error": err_msg})
                        logger.warning("TTS task failed: %s", err_msg)
                    break
            elif msg.type in {aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR}:
                if raise_on_early_close and not yielded:
                    raise ConnectionResetError("pre-warmed TTS socket closed before audio")
                break

    async def synthesize_stream(self, task_id: str, text_chunks: AsyncIterator[str]) -> AsyncIterator[bytes]:
        """Bi-directionally stream LLM clauses in and yield raw PCM16LE bytes out."""
        ws, was_warm = await self._take_ws()
        self.last_failed_sentences = []
        sent_texts: list[str] = []
        yielded_any = False

        async def _send(target_ws: aiohttp.ClientWebSocketResponse, text: str) -> None:
            payload: dict[str, Any] = {"action": "continue-task", "task_id": task_id, "text": text}
            if self._voice:
                payload["voice"] = self._voice
            await target_ws.send_json(payload)

        async def _sender(target_ws: aiohttp.ClientWebSocketResponse, replay: list[str] | None = None) -> None:
            sent_any = False
            for prev in replay or ():
                await _send(target_ws, prev)
                sent_any = True
            async for chunk in text_chunks:
                if text := chunk.strip():
                    if replay is None:
                        sent_texts.append(text)
                    await _send(target_ws, text)
                    sent_any = True
            if sent_any:
                await target_ws.send_json({"action": "finish-task", "task_id": task_id})
            else:
                await target_ws.close()

        sender_task = asyncio.create_task(_sender(ws))
        try:
            async for pcm in self._drain_ws(ws, raise_on_early_close=was_warm):
                yielded_any = True
                yield pcm
            await sender_task
        except (aiohttp.ClientError, OSError, ConnectionError) as exc:
            if not (was_warm and not yielded_any and sent_texts):
                raise
            logger.debug("Pre-warmed TTS socket stale (%s), reconnecting fresh", exc)
            sender_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, aiohttp.ClientError, OSError):
                await sender_task
            if not ws.closed:
                with contextlib.suppress(aiohttp.ClientError, OSError):
                    await ws.close()
            ws = await (await self._ensure_session()).ws_connect(self._url, heartbeat=20.0)
            sender_task = asyncio.create_task(_sender(ws, replay=sent_texts))
            async for pcm in self._drain_ws(ws, raise_on_early_close=False):
                yield pcm
            await sender_task
        except asyncio.CancelledError:
            sender_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, aiohttp.ClientError, OSError):
                await sender_task
            if not ws.closed:
                with contextlib.suppress(aiohttp.ClientError, OSError):
                    await ws.send_json({"action": "cancel-task", "task_id": task_id})
            raise
        finally:
            if not sender_task.done():
                sender_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, aiohttp.ClientError, OSError):
                    await sender_task
            if not ws.closed:
                with contextlib.suppress(aiohttp.ClientError, OSError):
                    await ws.close()
            self._schedule_warmup()

    async def close(self) -> None:
        if self._warmup_task and not self._warmup_task.done():
            self._warmup_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, aiohttp.ClientError, OSError):
                await self._warmup_task
        self._warmup_task = None
        if self._idle_ws and not self._idle_ws.closed:
            with contextlib.suppress(aiohttp.ClientError, OSError):
                await self._idle_ws.close()
        self._idle_ws = None
        if self._session and not self._session.closed:
            await self._session.close()
        self._session = None
