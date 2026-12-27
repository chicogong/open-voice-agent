"""Streaming OpenAI-compatible SSE LLM client with speech sanitizer, chunker, and tool calling."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal

import aiohttp

_FIRST_CLAUSE_BREAK = frozenset("，。！？；：、,.!?;:\n")
_SENTENCE_BREAK = frozenset("。！？.!?\n")
_SOFT_BREAK = frozenset("，；：,;:")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_BRACKET_NOTE_RE = re.compile(
    r"（[^）]{1,16}）|\([^)]{1,20}\)|【[^】]{1,16}】|\[[^\]]{1,20}\]"
)
_LIST_PREFIX_RE = re.compile(r"(?m)^\s*(?:[-•*]\s+|\d+[.)、]\s+)")
_MARKDOWN_RE = re.compile(r"[*#`_~>]+")
_EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0000FE0F\U0000200D]+"
)
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(slots=True)
class LlmChunk:
    """Typed streaming output from an OpenAI-compatible chat completion."""

    kind: Literal["text", "tool_call"]
    text: str = ""
    tool_id: str = ""
    tool_name: str = ""
    tool_args: dict[str, Any] = field(default_factory=dict)


def clean_for_speech(text: str) -> str:
    """Strip markdown, URLs, stage directions, list bullets, and emojis before TTS."""
    out = _MD_LINK_RE.sub(r"\1", text)
    out = _URL_RE.sub("", out)
    out = _BRACKET_NOTE_RE.sub("", out)
    out = _LIST_PREFIX_RE.sub("", out)
    out = _MARKDOWN_RE.sub("", out)
    out = _EMOJI_RE.sub("", out)
    out = _WHITESPACE_RE.sub(" ", out.replace("\r", ""))
    return out.strip()


class SentenceChunker:
    """Splits streaming LLM deltas into low-latency speakable clauses."""

    def __init__(
        self,
        *,
        first_min_chars: int = 2,
        first_max_chars: int = 14,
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
            else:
                if ch in _SENTENCE_BREAK and i + 1 >= 4:
                    return i + 1
                if ch in _SOFT_BREAK and i + 1 >= self._next_soft_chars:
                    return i + 1

        if not self._emitted_first and len(self._buf) >= self._first_max_chars:
            space_idx = self._buf.rfind(" ", self._first_min_chars, self._first_max_chars + 1)
            if space_idx >= self._first_min_chars:
                return space_idx + 1
            return self._first_max_chars
        return None


class StreamingLlm:
    """Minimal aiohttp SSE client for any OpenAI-compatible /chat/completions endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "local",
        *,
        temperature: float = 0.4,
        max_tokens: int = 220,
        timeout_s: float = 30.0,
    ) -> None:
        self._endpoint = base_url.rstrip("/") + "/chat/completions"
        self._model = model
        self._api_key = api_key
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout = aiohttp.ClientTimeout(total=timeout_s, sock_connect=5.0)
        self._session: aiohttp.ClientSession | None = None

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=self._timeout)
        return self._session

    async def stream_chat(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        """Yield incremental assistant text deltas as soon as they arrive over SSE."""
        async for chunk in self.stream_chat_with_tools(messages, tools=None):
            if chunk.kind == "text" and chunk.text:
                yield chunk.text

    async def stream_chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[LlmChunk]:
        """Yield incremental text deltas and assembled function tool calls over SSE."""
        session = await self._ensure_session()
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "stream": True,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        pending_tools: dict[int, dict[str, str]] = {}

        async with session.post(self._endpoint, json=payload, headers=headers) as resp:
            if tools and getattr(resp, "status", 200) == 400:
                # Some local OpenAI-compatible servers reject `tools`; retry cleanly without tools.
                async for fallback_chunk in self.stream_chat_with_tools(messages, tools=None):
                    yield fallback_chunk
                return
            resp.raise_for_status()
            async for raw_line in resp.content:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = obj.get("choices")
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if isinstance(content, str) and content:
                    yield LlmChunk(kind="text", text=content)

                tool_deltas = delta.get("tool_calls")
                if isinstance(tool_deltas, list):
                    for td in tool_deltas:
                        if not isinstance(td, dict):
                            continue
                        idx = int(td.get("index", 0))
                        entry = pending_tools.setdefault(
                            idx, {"id": "", "name": "", "arguments": ""}
                        )
                        if isinstance(td.get("id"), str) and td["id"]:
                            entry["id"] = td["id"]
                        fn = td.get("function") or {}
                        if isinstance(fn.get("name"), str) and fn["name"]:
                            entry["name"] += fn["name"]
                        if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                            entry["arguments"] += fn["arguments"]

        for idx in sorted(pending_tools):
            entry = pending_tools[idx]
            name = entry["name"].strip()
            if not name:
                continue
            raw_args = entry["arguments"].strip()
            parsed_args: dict[str, Any] = {}
            if raw_args:
                try:
                    loaded = json.loads(raw_args)
                    if isinstance(loaded, dict):
                        parsed_args = loaded
                except json.JSONDecodeError:
                    parsed_args = {}
            yield LlmChunk(
                kind="tool_call",
                tool_id=entry["id"] or f"call_{idx}",
                tool_name=name,
                tool_args=parsed_args,
            )

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None
