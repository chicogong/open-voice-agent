"""Incremental sentence segmentation for LLM-to-TTS handoff."""

from __future__ import annotations

import re

_BOUNDARY = re.compile(r"[。！？!?；;\n]")


class SentenceBuffer:
    """Emit complete speakable sentences while retaining an unfinished tail."""

    def __init__(self, *, max_chars: int = 80) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        self.max_chars = max_chars
        self._buffer = ""

    def push(self, text: str) -> tuple[str, ...]:
        self._buffer += text
        ready: list[str] = []
        while self._buffer:
            boundary = _BOUNDARY.search(self._buffer)
            if boundary is not None:
                end = boundary.end()
            elif len(self._buffer) > self.max_chars:
                end = self._split_long_text()
            else:
                break
            sentence = self._buffer[:end].strip()
            self._buffer = self._buffer[end:].lstrip()
            if sentence:
                ready.append(sentence)
        return tuple(ready)

    def flush(self) -> str | None:
        tail = self._buffer.strip()
        self._buffer = ""
        return tail or None

    def _split_long_text(self) -> int:
        window = self._buffer[: self.max_chars + 1]
        for marker in ("，", ",", "、", " "):
            index = window.rfind(marker)
            if index >= self.max_chars // 2:
                return index + 1
        return self.max_chars
