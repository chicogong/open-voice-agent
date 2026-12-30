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
_ABBREV_WORDS = frozenset({
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc",
    "fig", "no", "inc", "ltd", "co", "dept", "est", "e.g", "i.e",
})
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+(?:\s*:?-{3,}:?\s*\|?)?\s*$")
_FENCE_RE = re.compile(r"^\s*(?:`{3,}|~{3,})")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_UNCLOSED_MD_LINK_RE = re.compile(r"\[[^\]]{1,40}(?:\](?:\([^)]*)?)?$")
_CLEAN_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:`{3,}|~{3,})[\s\S]*?(?:`{3,}|~{3,})"), ""),
    (re.compile(r"(?m)^\s*\|?(?:\s*:?-{3,}:?\s*\|)+(?:\s*:?-{3,}:?\s*\|?)?\s*$"), ""),
    (re.compile(r"\[([^\]]+)\]\([^)]+\)"), r"\1"),
    (re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE), ""),
    (re.compile(r"（[^）]{1,16}）|\([^)]{1,20}\)|【[^】]{1,16}】|\[[^\]]{1,20}\]"), ""),
    (re.compile(r"(?m)^\s*(?:[-•*]\s+|\d+[.)、]\s+)"), ""),
    (re.compile(r"(?m)^\s*-{3,}\s*$"), ""),
    (re.compile(r"[*#`_~>|]+"), ""),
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


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if _TABLE_SEP_RE.match(stripped):
        return True
    return stripped.count("|") >= 2 and (stripped.startswith("|") or stripped.endswith("|"))


def _is_ascii_alnum(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


def _is_cjk_char(ch: str) -> bool:
    o = ord(ch)
    return 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0xF900 <= o <= 0xFAFF


def _is_abbreviation_dot(buf: str, dot_idx: int) -> bool:
    start = dot_idx - 1
    while start >= 0 and ((buf[start].isascii() and buf[start].isalpha()) or buf[start] == "."):
        start -= 1
    token = buf[start + 1 : dot_idx].lower()
    if not token:
        return False
    if token in _ABBREV_WORDS:
        return True
    # Single-letter initials like "U.S." or "J."
    return len(token) == 1 and token.isascii() and token.isalpha() and (start < 0 or not _is_ascii_alnum(buf[start]))


class SentenceChunker:
    """Splits streaming LLM deltas into low-latency speakable clauses.

    Features:
    - Dual-track window: eager short cut on the first clause (when ``first_short_cut=True``)
      to minimize TTFA, then a larger natural window for subsequent clauses.
    - Decimal / version / abbreviation lookahead so trailing dots like ``"3."`` wait for
      the next delta instead of splitting prematurely.
    - Markdown-aware streaming filter for tables and fenced code blocks that emits a concise
      spoken placeholder once per block and immediately resumes chunking following prose.
    """

    def __init__(
        self,
        *,
        first_min_chars: int = 2,
        first_max_chars: int = 14,
        first_max_cjk_chars: int | None = None,
        next_soft_chars: int = 24,
        first_short_cut: bool = True,
        table_placeholder: str = "可以在对话中查看表格内容。",
        code_placeholder: str = "可以在对话中查看代码内容。",
    ) -> None:
        self._first_min = max(1, first_min_chars)
        self._first_max = max(self._first_min, first_max_chars)
        self._first_max_cjk = max(self._first_min, int(first_max_cjk_chars)) if first_max_cjk_chars is not None else None
        self._next_soft = max(4, next_soft_chars)
        self._first_short_cut = bool(first_short_cut)
        self._table_placeholder = table_placeholder
        self._code_placeholder = code_placeholder
        self._buf = ""
        self._emitted = False
        self._in_table = False
        self._in_code = False

    def feed(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buf += delta.replace("\r", "")
        chunks: list[str] = []
        self._drain(chunks, final=False)
        return chunks

    def flush(self) -> str:
        chunks: list[str] = []
        self._drain(chunks, final=True)
        return " ".join(chunks).strip()

    def _emit_piece(self, raw: str, chunks: list[str]) -> None:
        piece = clean_for_speech(raw)
        if piece:
            chunks.append(piece)
            self._emitted = True

    def _drain(self, chunks: list[str], *, final: bool) -> None:
        while self._buf:
            # 1. Inside fenced code block: swallow lines until closing fence
            if self._in_code:
                nl = self._buf.find("\n")
                if nl == -1:
                    if final:
                        if _FENCE_RE.match(self._buf):
                            rest = _FENCE_RE.sub("", self._buf, count=1).strip()
                            self._buf = rest
                            self._in_code = False
                            if rest:
                                continue
                            return
                        self._buf = ""
                        self._in_code = False
                    return
                line = self._buf[:nl]
                self._buf = self._buf[nl + 1 :]
                if _FENCE_RE.match(line):
                    self._in_code = False
                continue

            # 2. Inside Markdown table: swallow table rows, immediately resume on non-table line
            if self._in_table:
                nl = self._buf.find("\n")
                if nl == -1:
                    if not final:
                        stripped = self._buf.lstrip()
                        if not stripped or stripped.startswith("|") or stripped.startswith("-") or stripped.startswith(":"):
                            return
                        # Clearly non-table prose has started on this line
                        self._in_table = False
                        continue
                    line = self._buf
                    self._buf = ""
                    if _is_table_line(line):
                        self._in_table = False
                        return
                    self._in_table = False
                    self._emit_piece(line, chunks)
                    return
                line = self._buf[:nl]
                if _is_table_line(line):
                    self._buf = self._buf[nl + 1 :]
                    continue
                if not line.strip():
                    self._buf = self._buf[nl + 1 :]
                    self._in_table = False
                    continue
                # Non-table prose right after table: exit table mode without consuming line
                self._in_table = False
                continue

            # 3. Check if buffer starts with a potential Markdown block (fence or table)
            stripped_head = self._buf.lstrip()
            if stripped_head.startswith(("```", "~~~")):
                nl = self._buf.find("\n")
                if nl == -1 and not final:
                    return
                self._buf = "" if nl == -1 else self._buf[nl + 1 :]
                self._in_code = True
                if self._code_placeholder:
                    self._emit_piece(self._code_placeholder, chunks)
                continue

            if stripped_head.startswith("|"):
                nl = self._buf.find("\n")
                if nl == -1 and not final:
                    return
                line = self._buf if nl == -1 else self._buf[:nl]
                if _is_table_line(line):
                    self._buf = "" if nl == -1 else self._buf[nl + 1 :]
                    self._in_table = True
                    if self._table_placeholder:
                        self._emit_piece(self._table_placeholder, chunks)
                    continue

            # 4. If a Markdown block starts later in the buffer after a newline, flush prose before it first
            block_pos = self._find_block_start()
            if block_pos is not None and block_pos > 0:
                prose = self._buf[:block_pos]
                self._buf = self._buf[block_pos:]
                self._emit_piece(prose, chunks)
                continue

            # 5. Hold incomplete potential fence/table prefix or unclosed markdown link
            if not final:
                if stripped_head in {"`", "``", "~", "~~"}:
                    return
                if _UNCLOSED_MD_LINK_RE.search(self._buf):
                    return

            # Collapse completed Markdown links [label](url) -> label before cutting so URLs never leak
            if "](" in self._buf:
                self._buf = _MD_LINK_RE.sub(r"\1", self._buf)

            # 6. Standard dual-track clause cutting
            cut = self._find_cut(final=final)
            if cut is None:
                if final:
                    tail, self._buf = self._buf, ""
                    self._emit_piece(tail, chunks)
                return
            raw = self._buf[:cut]
            self._buf = self._buf[cut:]
            self._emit_piece(raw, chunks)

    def _find_block_start(self) -> int | None:
        pos = 0
        while (nl := self._buf.find("\n", pos)) != -1:
            line_start = nl + 1
            if line_start >= len(self._buf):
                break
            next_nl = self._buf.find("\n", line_start)
            line = self._buf[line_start:] if next_nl == -1 else self._buf[line_start:next_nl]
            stripped = line.lstrip()
            if stripped.startswith(("```", "~~~")) or _is_table_line(line):
                return line_start
            pos = line_start
        return None

    def _find_cut(self, *, final: bool = False) -> int | None:
        buf = self._buf
        use_first_short = self._first_short_cut and not self._emitted
        cjk_count = 0
        for i, ch in enumerate(buf):
            if _is_cjk_char(ch):
                cjk_count += 1
            if ch == ".":
                # Decimal / version / domain lookahead (3.14, v2.0.1, api.example.test)
                if i > 0 and _is_ascii_alnum(buf[i - 1]):
                    if i == len(buf) - 1:
                        if not final and buf[i - 1].isdigit():
                            return None
                    elif _is_ascii_alnum(buf[i + 1]):
                        continue
                # Ellipsis lookahead: hold trailing dot after another dot
                if i > 0 and buf[i - 1] == "." and i == len(buf) - 1 and not final:
                    return None
                # English abbreviation lookahead (Dr., Mr., vs., e.g., etc.)
                if _is_abbreviation_dot(buf, i):
                    continue
            if use_first_short:
                if i >= self._first_max:
                    break
                if ch in _FIRST_CLAUSE_BREAK and i + 1 >= self._first_min:
                    return i + 1
                if self._first_max_cjk is not None and cjk_count >= self._first_max_cjk:
                    # Prefer immediate following punctuation if already buffered, else cut cleanly at CJK boundary
                    if i + 1 < len(buf) and buf[i + 1] in _FIRST_CLAUSE_BREAK:
                        return i + 2
                    if not final and (ch.isdigit() or ch == "."):
                        return None
                    return i + 1
            elif (ch in _SENTENCE_BREAK and i + 1 >= 4) or (ch in _SOFT_BREAK and i + 1 >= self._next_soft):
                return i + 1
        if use_first_short and len(buf) >= self._first_max:
            sp = buf.rfind(" ", self._first_min, self._first_max + 1)
            if sp >= self._first_min:
                return sp + 1
            tail_ch = buf[self._first_max - 1]
            if not final and (tail_ch.isdigit() or tail_ch == ".") and len(buf) < self._first_max + 12:
                return None
            return self._first_max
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
