"""Incremental sentence segmentation for LLM-to-TTS handoff."""

from __future__ import annotations

import re
import unicodedata

_BOUNDARY = re.compile(r"[。！？!?；;\n]")


def normalize_speakable_text(text: str) -> str:
    """Remove emoji presentation code points that local phoneme tables cannot speak."""

    kept = []
    for character in text:
        category = unicodedata.category(character)
        if category in {"So", "Sk"} or character in {"\u200d", "\ufe0e", "\ufe0f"}:
            continue
        kept.append(character)
    normalized = re.sub(r"[ \t]{2,}", " ", "".join(kept))
    normalized = re.sub(r"[ \t]+([，。！？!?；;,.])", r"\1", normalized)
    return normalized.strip()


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
