"""Streaming OpenAI-compatible SSE LLM client with speech sanitizer, chunker, and tool calling."""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal

import aiohttp

_FIRST_CLAUSE_BREAK = frozenset("，。！？；：、,.!?;:\n")
_SENTENCE_BREAK = frozenset("。！？.!?\n")
_SOFT_BREAK = frozenset("，；：,;:")
_CLEAN_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\[([^\]]+)\]\([^)]+\)"), r"\1"),
    (re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE), ""),
    (re.compile(r"（[^）]{1,16}）|\([^)]{1,20}\)|【[^】]{1,16}】|\[[^\]]{1,20}\]"), ""),
    (re.compile(r"(?m)^\s*(?:[-•*]\s+|\d+[.)、]\s+)"), ""),
    (re.compile(r"[*#`_~>]+"), ""),
    (re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0000FE0F\U0000200D]+"), ""),
    (re.compile(r"\s+"), " "),
)


@dataclass(slots=True)
class LlmChunk:
    kind: Literal["text", "tool_call"]
    text: str = ""
    tool_id: str = ""
    tool_name: str = ""
    tool_args: dict[str, Any] = field(default_factory=dict)


def clean_for_speech(text: str) -> str:
    out = text.replace("\r", "")
    for pattern, repl in _CLEAN_PATTERNS:
        out = pattern.sub(repl, out)
    return out.strip()


class SentenceChunker:
    """Splits streaming LLM deltas into low-latency speakable clauses."""

    def __init__(self, *, first_min_chars: int = 2, first_max_chars: int = 14, next_soft_chars: int = 24) -> None:
        self._first_min, self._first_max, self._next_soft = first_min_chars, first_max_chars, next_soft_chars
        self._buf, self._emitted = "", False

    def feed(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buf += delta
        chunks: list[str] = []
        while self._buf and (cut := self._find_cut()) is not None:
            piece = clean_for_speech(self._buf[:cut])
            self._buf = self._buf[cut:]
            if piece:
                chunks.append(piece)
                self._emitted = True
        return chunks

    def flush(self) -> str:
        piece, self._buf = clean_for_speech(self._buf), ""
        if piece:
            self._emitted = True
        return piece

    def _find_cut(self) -> int | None:
        buf = self._buf
        for i, ch in enumerate(buf):
            if ch == "." and 0 < i < len(buf) - 1 and buf[i - 1].isdigit() and buf[i + 1].isdigit():
                continue
            if not self._emitted:
                if i >= self._first_max:
                    break
                if ch in _FIRST_CLAUSE_BREAK and i + 1 >= self._first_min:
                    return i + 1
            elif (ch in _SENTENCE_BREAK and i + 1 >= 4) or (ch in _SOFT_BREAK and i + 1 >= self._next_soft):
                return i + 1
        if not self._emitted and len(buf) >= self._first_max:
            sp = buf.rfind(" ", self._first_min, self._first_max + 1)
            return sp + 1 if sp >= self._first_min else self._first_max
        return None


_WARMED_LLM_KEYS: set[tuple[str, str]] = set()


def clear_llm_warmup_cache() -> None:
    """Clear process-wide LLM warmup deduplication cache (primarily for tests)."""
    _WARMED_LLM_KEYS.clear()


class StreamingLlm:
    """Minimal aiohttp SSE client for any OpenAI-compatible /chat/completions endpoint."""

    def __init__(
        self, base_url: str, model: str, api_key: str = "local",
        *, temperature: float = 0.4, max_tokens: int = 220, timeout_s: float = 30.0,
    ) -> None:
        self._endpoint = base_url.rstrip("/") + "/chat/completions"
        self._model, self._api_key = model, api_key
        self._temperature, self._max_tokens = temperature, max_tokens
        self._timeout = aiohttp.ClientTimeout(total=timeout_s, sock_connect=5.0)
        self._session: aiohttp.ClientSession | None = None

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=self._timeout)
        return self._session

    async def stream_chat(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        async for chunk in self.stream_chat_with_tools(messages, tools=None):
            if chunk.kind == "text" and chunk.text:
                yield chunk.text

    async def stream_chat_with_tools(
        self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None
    ) -> AsyncIterator[LlmChunk]:
        session = await self._ensure_session()
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {self._api_key}"} if self._api_key else {})}
        payload: dict[str, Any] = {
            "model": self._model, "messages": messages, "stream": True,
            "temperature": self._temperature, "max_tokens": self._max_tokens,
            **({"tools": tools, "tool_choice": "auto"} if tools else {}),
        }
        pending: dict[int, dict[str, str]] = {}

        async with session.post(self._endpoint, json=payload, headers=headers) as resp:
            if tools and getattr(resp, "status", 200) in {400, 422}:
                async for fallback in self.stream_chat_with_tools(messages, tools=None):
                    yield fallback
                return
            resp.raise_for_status()
            async for raw_line in resp.content:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    choices = json.loads(data_str).get("choices")
                except json.JSONDecodeError:
                    continue
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                if isinstance(delta.get("content"), str) and delta["content"]:
                    yield LlmChunk(kind="text", text=delta["content"])
                for td in delta.get("tool_calls") or ():
                    if not isinstance(td, dict):
                        continue
                    e = pending.setdefault(int(td.get("index", 0)), {"id": "", "name": "", "arguments": ""})
                    if isinstance(td.get("id"), str) and td["id"]:
                        e["id"] = td["id"]
                    fn = td.get("function") or {}
                    e["name"] += str(fn.get("name") or "")
                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, dict):
                        e["arguments"] += json.dumps(raw_args, ensure_ascii=False)
                    elif raw_args is not None:
                        e["arguments"] += str(raw_args)

        for idx in sorted(pending):
            e = pending[idx]
            if not e["name"].strip():
                continue
            try:
                loaded = json.loads(e["arguments"]) if e["arguments"].strip() else {}
                parsed = loaded if isinstance(loaded, dict) else {}
            except json.JSONDecodeError:
                parsed = {}
            yield LlmChunk(kind="tool_call", tool_id=e["id"] or f"call_{idx}", tool_name=e["name"].strip(), tool_args=parsed)

    async def warmup(self, *, force: bool = False) -> None:
        """Best-effort 1-token prewarm (deduplicated per endpoint+model) so local Ollama loads weights before round 1."""
        key = (self._endpoint, self._model)
        if not force and key in _WARMED_LLM_KEYS:
            return
        session = await self._ensure_session()
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {self._api_key}"} if self._api_key else {})}
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
            "max_tokens": 1,
            "temperature": 0.0,
        }
        with contextlib.suppress(aiohttp.ClientError, OSError, TimeoutError):
            async with session.post(
                self._endpoint,
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=15.0, sock_connect=2.0),
            ) as resp:
                await resp.read()
                if getattr(resp, "status", 200) < 400:
                    _WARMED_LLM_KEYS.add(key)

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None
