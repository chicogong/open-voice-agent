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
HintProvider = Callable[[], Awaitable[list[str] | tuple[str, ...]]]


async def resolve_asr_context_hints(
    hotwords_provider: HintProvider | None = None,
    context_provider: HintProvider | None = None,
    *,
    timeout_ms: int = 150,
    max_hotwords: int = 50,
    max_context: int = 5,
) -> tuple[list[str], list[str], dict[str, str]]:
    """Fetch ASR hotwords and context sentences in parallel with bounded timeout.

    Any single-branch error or timeout degrades silently without failing the other branch.
    """
    timeout_s = max(0.01, timeout_ms / 1000.0)

    async def _run_branch(provider: HintProvider | None) -> list[str]:
        if provider is None:
            return []
        raw = await asyncio.wait_for(provider(), timeout=timeout_s)
        seen: set[str] = set()
        out: list[str] = []
        for item in raw:
            cleaned = str(item).strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                out.append(cleaned)
        return out

    hw_res, ctx_res = await asyncio.gather(
        _run_branch(hotwords_provider),
        _run_branch(context_provider),
        return_exceptions=True,
    )
    errors: dict[str, str] = {}
    if isinstance(hw_res, BaseException):
        errors["hotwords"] = type(hw_res).__name__
        hotwords: list[str] = []
    else:
        hotwords = hw_res[:max_hotwords]

    if isinstance(ctx_res, BaseException):
        errors["context"] = type(ctx_res).__name__
        context_sentences: list[str] = []
    else:
        context_sentences = ctx_res[:max_context]

    return hotwords, context_sentences, errors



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
        self._pending_hotwords: list[str] = []
        self._pending_context: list[str] = []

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
            if self._pending_hotwords or self._pending_context:
                await self._send_context_frame()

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

    async def configure_context(
        self,
        *,
        hotwords: list[str] | None = None,
        context_sentences: list[str] | None = None,
    ) -> bool:
        """Update and best-effort push hotwords/context hints without blocking audio."""
        if hotwords is not None:
            self._pending_hotwords = [w.strip() for w in hotwords if w and w.strip()]
        if context_sentences is not None:
            self._pending_context = [s.strip() for s in context_sentences if s and s.strip()]
        if self._ws is None or self._ws.closed:
            return False
        return await self._send_context_frame()

    async def _send_context_frame(self) -> bool:
        if self._ws is None or self._ws.closed:
            return False
        payload = {
            "type": "context",
            "utterance_id": self._utterance_id,
            "hotwords": self._pending_hotwords,
            "context": self._pending_context,
        }
        try:
            await self._ws.send_str(json.dumps(payload, ensure_ascii=False))
            return True
        except (aiohttp.ClientError, OSError, RuntimeError) as exc:
            logger.debug("ASR context hint push skipped: %s", exc)
            return False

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
