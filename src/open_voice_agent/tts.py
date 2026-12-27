"""Streaming WebSocket TTS client (CosyVoice3 /v1/audio/stream)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
from collections.abc import AsyncIterator
from typing import Any

import aiohttp


class StreamingTts:
    """Streams text clauses to CosyVoice3 over WebSocket and yields 24 kHz PCM16LE chunks."""

    def __init__(self, url: str, *, voice: str = "", sample_rate: int = 24_000) -> None:
        self._url = url
        self._voice = voice
        self.sample_rate = sample_rate
        self._session: aiohttp.ClientSession | None = None

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def synthesize_stream(
        self,
        task_id: str,
        text_chunks: AsyncIterator[str],
    ) -> AsyncIterator[bytes]:
        """Bi-directionally stream LLM clauses in and yield raw PCM16LE bytes out."""
        session = await self._ensure_session()
        ws = await session.ws_connect(self._url, heartbeat=20.0)
        cancelled = False

        async def _sender() -> None:
            sent_any = False
            async for chunk in text_chunks:
                text = chunk.strip()
                if not text:
                    continue
                payload: dict[str, Any] = {
                    "action": "continue-task",
                    "task_id": task_id,
                    "text": text,
                }
                if self._voice:
                    payload["voice"] = self._voice
                await ws.send_json(payload)
                sent_any = True
            if sent_any:
                await ws.send_json({"action": "finish-task", "task_id": task_id})
            else:
                await ws.close()

        sender_task = asyncio.create_task(_sender())
        try:
            async for msg in ws:
                if msg.type is aiohttp.WSMsgType.BINARY:
                    if msg.data:
                        yield bytes(msg.data)
                elif msg.type is aiohttp.WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except json.JSONDecodeError:
                        continue
                    audio_b64 = data.get("audio")
                    if isinstance(audio_b64, str) and audio_b64:
                        yield base64.b64decode(audio_b64)
                    event = data.get("event")
                    if event in {"task-finished", "task-failed", "task-cancelled"} or data.get("done"):
                        break
                elif msg.type in {aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR}:
                    break
            await sender_task
        except asyncio.CancelledError:
            cancelled = True
            sender_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await sender_task
            if not ws.closed:
                with contextlib.suppress(Exception):
                    await ws.send_json({"action": "cancel-task", "task_id": task_id})
            raise
        finally:
            if not sender_task.done():
                sender_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await sender_task
            if not ws.closed:
                with contextlib.suppress(Exception):
                    await ws.close()
            _ = cancelled

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None
