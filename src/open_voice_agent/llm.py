"""Streaming OpenAI-compatible SSE LLM client with eager first-clause chunker."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator

import aiohttp

_FIRST_CLAUSE_BREAK = frozenset("，。！？；：、,.!?;:\n")
_SENTENCE_BREAK = frozenset("。！？.!?\n")
_SOFT_BREAK = frozenset("，；：,;:")
_MARKDOWN_RE = re.compile(r"[*#`_~]+")


def clean_for_speech(text: str) -> str:
    """Strip markdown syntax so TTS never reads formatting tokens aloud."""
    return _MARKDOWN_RE.sub("", text).replace("\r", "").strip()


class SentenceChunker:
    """Splits streaming LLM deltas into low-latency speakable clauses."""

    def __init__(
        self,
        *,
        first_min_chars: int = 4,
        first_max_chars: int = 16,
        next_soft_chars: int = 24,
    ) -> None:
        self._first_min_chars = first_min_chars
        self._first_max_chars = first_max_chars
        self._next_soft_chars = next_soft_chars
        self._buf = ""
        self._emitted_first = False

    def feed(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buf += delta
        chunks: list[str] = []

        while self._buf:
            cut = self._find_cut_index()
            if cut is None:
                break
            piece = clean_for_speech(self._buf[:cut])
            self._buf = self._buf[cut:]
            if piece:
                chunks.append(piece)
                self._emitted_first = True

        return chunks

    def flush(self) -> str:
        piece = clean_for_speech(self._buf)
        self._buf = ""
        if piece:
            self._emitted_first = True
        return piece

    def _find_cut_index(self) -> int | None:
        for i, ch in enumerate(self._buf):
            if (
                ch == "."
                and 0 < i < len(self._buf) - 1
                and self._buf[i - 1].isdigit()
                and self._buf[i + 1].isdigit()
            ):
                continue
            if not self._emitted_first:
                if ch in _FIRST_CLAUSE_BREAK and i + 1 >= self._first_min_chars:
                    return i + 1
                # No punctuation yet, but the opening clause is already long enough to speak.
                if i + 1 >= self._first_max_chars and ch not in _FIRST_CLAUSE_BREAK:
                    return i + 1
            else:
                if ch in _SENTENCE_BREAK:
                    return i + 1
                if ch in _SOFT_BREAK and i + 1 >= self._next_soft_chars:
                    return i + 1
        return None


class StreamingLlm:
    """Streams token deltas from any OpenAI-compatible /chat/completions endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "local",
        *,
        temperature: float = 0.4,
        max_tokens: int = 220,
    ) -> None:
        self._endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self._model = model
        self._api_key = api_key
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._session: aiohttp.ClientSession | None = None

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=30)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    async def stream_chat(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        """Yield incremental text deltas from SSE stream."""
        session = await self._ensure_session()
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self._model,
            "messages": messages,
            "stream": True,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }

        async with session.post(self._endpoint, json=payload, headers=headers) as resp:
            resp.raise_for_status()
            async for raw_line in resp.content:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    event = json.loads(body)
                except json.JSONDecodeError:
                    continue
                choices = event.get("choices")
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if isinstance(content, str) and content:
                    yield content

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None
