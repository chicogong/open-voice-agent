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


class Pcm16Aligner:
    """Keep PCM16LE output even-sized. An odd trailing byte is held for the next chunk."""

    def __init__(self) -> None:
        self._carry = b""

    def push(self, chunk: bytes) -> bytes:
        data = self._carry + chunk
        if len(data) % 2:
            self._carry = data[-1:]
            return data[:-1]
        self._carry = b""
        return data

    def flush(self) -> bytes:
        self._carry = b""
        return b""


class StreamingTts:
    """Streams text clauses to CosyVoice3 over WebSocket and yields 24 kHz PCM16LE chunks."""

    def __init__(self, url: str, *, voice: str = "", sample_rate: int = 24_000) -> None:
        self._url = url
        self._voice = voice
        self.sample_rate = sample_rate
        self._session: aiohttp.ClientSession | None = None
        self._idle_ws: aiohttp.ClientWebSocketResponse | None = None
        self._warmup_task: asyncio.Task[None] | None = None
        self._warm_lock = asyncio.Lock()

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
        """Open the TTS websocket ahead of the next turn so the handshake is not on the critical path."""
        async with self._warm_lock:
            if self._idle_ws is not None and not self._idle_ws.closed:
                return
            session = await self._ensure_session()
            try:
                self._idle_ws = await session.ws_connect(self._url, heartbeat=20.0)
            except (aiohttp.ClientError, OSError, TimeoutError) as exc:
                logger.debug("TTS warmup failed: %s", exc)
                self._idle_ws = None

    async def _take_ws(self) -> tuple[aiohttp.ClientWebSocketResponse, bool]:
        async with self._warm_lock:
            ws = self._idle_ws
            self._idle_ws = None
        if ws is not None and not ws.closed:
            return ws, True
        session = await self._ensure_session()
        return await session.ws_connect(self._url, heartbeat=20.0), False

    def _schedule_warmup(self) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._warmup_task is None or self._warmup_task.done():
            self._warmup_task = loop.create_task(self.warmup())

    async def synthesize_stream(
        self,
        task_id: str,
        text_chunks: AsyncIterator[str],
    ) -> AsyncIterator[bytes]:
        """Bi-directionally stream LLM clauses in and yield raw PCM16LE bytes out."""
        ws, was_warm = await self._take_ws()
        aligner = Pcm16Aligner()
        sent_texts: list[str] = []
        yielded_any = False

        async def _send_clause(target_ws: aiohttp.ClientWebSocketResponse, text: str) -> None:
            payload: dict[str, Any] = {
                "action": "continue-task",
                "task_id": task_id,
                "text": text,
            }
            if self._voice:
                payload["voice"] = self._voice
            await target_ws.send_json(payload)

        async def _sender(target_ws: aiohttp.ClientWebSocketResponse) -> None:
            sent_any = False
            async for chunk in text_chunks:
                text = chunk.strip()
                if not text:
                    continue
                sent_texts.append(text)
                await _send_clause(target_ws, text)
                sent_any = True
            if sent_any:
                await target_ws.send_json({"action": "finish-task", "task_id": task_id})
            else:
                await target_ws.close()

        sender_task = asyncio.create_task(_sender(ws))
        try:
            async for msg in ws:
                if msg.type is aiohttp.WSMsgType.BINARY:
                    if msg.data:
                        aligned = aligner.push(bytes(msg.data))
                        if aligned:
                            yielded_any = True
                            yield aligned
                elif msg.type is aiohttp.WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except json.JSONDecodeError:
                        continue
                    audio_b64 = data.get("audio")
                    if isinstance(audio_b64, str) and audio_b64:
                        aligned = aligner.push(base64.b64decode(audio_b64))
                        if aligned:
                            yielded_any = True
                            yield aligned
                    event = data.get("event")
                    if event in {"task-finished", "task-failed", "task-cancelled"} or data.get("done"):
                        break
                elif msg.type in {aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR}:
                    if was_warm and not yielded_any and sent_texts:
                        raise ConnectionResetError("pre-warmed TTS socket closed before audio")
                    break
            await sender_task
        except (aiohttp.ClientError, OSError, ConnectionError) as exc:
            if not (was_warm and not yielded_any and sent_texts):
                raise
            # Pre-warmed socket timed out on server side; transparently reconnect once and replay sent clauses.
            logger.debug("Pre-warmed TTS socket stale (%s), reconnecting fresh", exc)
            if not sender_task.done():
                sender_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, aiohttp.ClientError, OSError):
                    await sender_task
            if not ws.closed:
                with contextlib.suppress(aiohttp.ClientError, OSError):
                    await ws.close()

            session = await self._ensure_session()
            ws = await session.ws_connect(self._url, heartbeat=20.0)
            aligner = Pcm16Aligner()

            async def _replay_and_continue() -> None:
                for prev in sent_texts:
                    await _send_clause(ws, prev)
                async for chunk in text_chunks:
                    text = chunk.strip()
                    if text:
                        await _send_clause(ws, text)
                await ws.send_json({"action": "finish-task", "task_id": task_id})

            sender_task = asyncio.create_task(_replay_and_continue())
            async for msg in ws:
                if msg.type is aiohttp.WSMsgType.BINARY and msg.data:
                    aligned = aligner.push(bytes(msg.data))
                    if aligned:
                        yield aligned
                elif msg.type is aiohttp.WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except json.JSONDecodeError:
                        continue
                    audio_b64 = data.get("audio")
                    if isinstance(audio_b64, str) and audio_b64:
                        aligned = aligner.push(base64.b64decode(audio_b64))
                        if aligned:
                            yield aligned
                    event = data.get("event")
                    if event in {"task-finished", "task-failed", "task-cancelled"} or data.get("done"):
                        break
                elif msg.type in {aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR}:
                    break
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
            # Always pre-warm the next socket (including post-barge-in) so the next turn has zero handshake delay.
            self._schedule_warmup()

    async def close(self) -> None:
        if self._warmup_task is not None and not self._warmup_task.done():
            self._warmup_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, aiohttp.ClientError, OSError):
                await self._warmup_task
        self._warmup_task = None
        if self._idle_ws is not None and not self._idle_ws.closed:
            with contextlib.suppress(aiohttp.ClientError, OSError):
                await self._idle_ws.close()
        self._idle_ws = None
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None
