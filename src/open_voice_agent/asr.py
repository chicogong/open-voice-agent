"""Persistent streaming WebSocket ASR client (json-pcm binary profile)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

import aiohttp

logger = logging.getLogger(__name__)
PartialCallback = Callable[[str], Awaitable[None]]


class StreamingAsr:
    """Streams raw 16 kHz PCM16LE frames to a remote ASR server (e.g. Sherpa-ONNX /ws/asr)."""

    def __init__(
        self,
        url: str,
        *,
        finish_timeout_s: float = 2.0,
        on_partial: PartialCallback | None = None,
    ) -> None:
        self._url = url
        self._finish_timeout_s = finish_timeout_s
        self._on_partial = on_partial

        self._session: aiohttp.ClientSession | None = None
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._reader: asyncio.Task[None] | None = None

        self._utterance_id = 1
        self._final_utterance_id = 0
        self._last_partial = ""
        self._final_queue: asyncio.Queue[str] = asyncio.Queue()
        self._connect_lock = asyncio.Lock()

    async def connect(self) -> None:
        async with self._connect_lock:
            if self._ws is not None and not self._ws.closed:
                return
            await self.close()
            while not self._final_queue.empty():
                with contextlib.suppress(asyncio.QueueEmpty):
                    self._final_queue.get_nowait()
            self._session = aiohttp.ClientSession()
            self._ws = await self._session.ws_connect(self._url, heartbeat=20.0)
            self._reader = asyncio.create_task(self._read_loop())

    async def _read_loop(self) -> None:
        assert self._ws is not None
        try:
            async for msg in self._ws:
                if msg.type is not aiohttp.WSMsgType.TEXT:
                    continue
                try:
                    data: dict[str, Any] = json.loads(msg.data)
                except json.JSONDecodeError:
                    continue

                uid = data.get("utterance_id")
                if isinstance(uid, int) and uid != self._utterance_id:
                    continue

                mtype = data.get("type")
                text = (data.get("text") or "").strip() if isinstance(data.get("text"), str) else ""

                if mtype == "partial" and text and text != self._last_partial:
                    self._last_partial = text
                    if self._on_partial is not None:
                        await self._on_partial(text)
                elif mtype == "final":
                    final_text = text or self._last_partial
                    self._last_partial = final_text
                    self._final_utterance_id = self._utterance_id
                    await self._final_queue.put(final_text)
        except asyncio.CancelledError:
            raise
        except (aiohttp.ClientError, OSError, RuntimeError) as exc:
            logger.debug("ASR read loop stopped: %s", exc)
        finally:
            # Unblock finish() immediately if the remote WS closes before sending final.
            if self._final_utterance_id != self._utterance_id:
                self._final_queue.put_nowait(self._last_partial)

    async def send_audio(self, pcm_16k: bytes) -> None:
        if not pcm_16k:
            return
        if self._ws is None or self._ws.closed:
            await self.connect()
        assert self._ws is not None
        await self._ws.send_bytes(pcm_16k)

    async def finish(self) -> str:
        """Signal end of utterance and return the finalized transcript immediately."""
        if self._ws is None or self._ws.closed:
            return self._last_partial.strip()

        await self._ws.send_str(json.dumps({"type": "end", "utterance_id": self._utterance_id}))
        try:
            text = await asyncio.wait_for(self._final_queue.get(), timeout=self._finish_timeout_s)
            return text.strip()
        except TimeoutError:
            return self._last_partial.strip()

    async def reset(self) -> None:
        """Advance utterance counter and clear remote decoder state for the next turn."""
        self._utterance_id += 1
        self._last_partial = ""
        while not self._final_queue.empty():
            with contextlib.suppress(asyncio.QueueEmpty):
                self._final_queue.get_nowait()

        if self._ws is not None and not self._ws.closed:
            with contextlib.suppress(aiohttp.ClientError, OSError, RuntimeError):
                await self._ws.send_str(json.dumps({"type": "reset", "utterance_id": self._utterance_id}))

    async def close(self) -> None:
        if self._reader is not None:
            self._reader.cancel()
            with contextlib.suppress(asyncio.CancelledError, aiohttp.ClientError, OSError):
                await self._reader
            self._reader = None
        if self._ws is not None:
            with contextlib.suppress(aiohttp.ClientError, OSError):
                await self._ws.close()
            self._ws = None
        if self._session is not None:
            with contextlib.suppress(aiohttp.ClientError, OSError):
                await self._session.close()
            self._session = None
