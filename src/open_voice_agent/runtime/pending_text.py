"""Multi-segment ASR pending-text buffer with semantic eagerness timeouts.

Bridges ``SmartTurnEngine`` ``WAIT`` directives across brief mid-thought pauses
so fragmented ASR utterances (e.g. ``"嗯..."`` + ``"我想问一下天气"``) merge into
a single coherent LLM turn instead of firing competing turns.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from open_voice_agent.runtime.turn_bridge import TurnAction


class SemanticEagerness(str, Enum):
    """How eagerly buffered partial/incomplete turns flush after silence."""

    HIGH = "high"
    NORMAL = "normal"
    LOW = "low"
    AUTO = "auto"

    def __str__(self) -> str:
        return self.value


_ZH_HESITATION_TAILS: tuple[str, ...] = (
    "然后",
    "就是",
    "那个",
    "但是",
    "因为",
    "所以",
    "如果",
    "而且",
    "或者",
    "比如",
    "还有",
    "嗯",
    "呃",
    "，",
    "、",
    "...",
    "……",
)


def _is_cjk(char: str) -> bool:
    code = ord(char)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3000 <= code <= 0x303F
        or 0xFF00 <= code <= 0xFFEF
    )


def merge_transcript_segments(segments: list[str] | tuple[str, ...]) -> str:
    """Join ASR segments with CJK-aware spacing (no spurious spaces between CJK chars)."""
    merged = ""
    for raw in segments:
        piece = raw.strip()
        if not piece:
            continue
        if not merged:
            merged = piece
            continue
        merged = f"{merged}{piece}" if _is_cjk(merged[-1]) and _is_cjk(piece[0]) else f"{merged} {piece}"
    return merged


@dataclass(frozen=True, slots=True)
class PendingTextConfig:
    """Configuration for multi-segment ASR buffering and eagerness timeouts."""

    eagerness: SemanticEagerness = SemanticEagerness.NORMAL
    high_timeout_ms: int = 300
    normal_timeout_ms: int = 700
    low_timeout_ms: int = 1400
    max_wait_ms: int = 2500
    max_segments: int = 8

    def __post_init__(self) -> None:
        if self.high_timeout_ms <= 0 or self.normal_timeout_ms <= 0 or self.low_timeout_ms <= 0:
            raise ValueError("eagerness timeouts must be positive")
        if self.max_wait_ms < self.high_timeout_ms:
            raise ValueError("max_wait_ms must be >= high_timeout_ms")
        if self.max_segments < 1:
            raise ValueError("max_segments must be >= 1")

    def timeout_for(self, merged_text: str) -> int:
        if self.eagerness is SemanticEagerness.HIGH:
            return self.high_timeout_ms
        if self.eagerness is SemanticEagerness.LOW:
            return self.low_timeout_ms
        if self.eagerness is SemanticEagerness.AUTO:
            stripped = merged_text.strip()
            if stripped.endswith(_ZH_HESITATION_TAILS):
                return self.low_timeout_ms
            if len(stripped) <= 4:
                return self.normal_timeout_ms
            return self.high_timeout_ms
        return self.normal_timeout_ms


class PendingTextBuffer:
    """Stateful buffer accumulating ``WAIT`` ASR segments until commit or timeout."""

    __slots__ = (
        "_config",
        "_first_buffered_ms",
        "_last_updated_ms",
        "_segments",
    )

    def __init__(self, config: PendingTextConfig | None = None) -> None:
        self._config = config or PendingTextConfig()
        self._segments: list[str] = []
        self._first_buffered_ms: int | None = None
        self._last_updated_ms: int | None = None

    @property
    def config(self) -> PendingTextConfig:
        return self._config

    @property
    def segment_count(self) -> int:
        return len(self._segments)

    @property
    def pending_text(self) -> str:
        return merge_transcript_segments(self._segments)

    def update_eagerness(self, eagerness: SemanticEagerness) -> None:
        self._config = PendingTextConfig(
            eagerness=eagerness,
            high_timeout_ms=self._config.high_timeout_ms,
            normal_timeout_ms=self._config.normal_timeout_ms,
            low_timeout_ms=self._config.low_timeout_ms,
            max_wait_ms=self._config.max_wait_ms,
            max_segments=self._config.max_segments,
        )

    def push(self, text: str, *, now_ms: int, action: TurnAction) -> str | None:
        """Accept a finalized ASR segment and return merged text when ready to commit."""
        cleaned = text.strip()
        if cleaned:
            if not self._segments or self._segments[-1] != cleaned:
                self._segments.append(cleaned)
            if self._first_buffered_ms is None:
                self._first_buffered_ms = now_ms
            self._last_updated_ms = now_ms

        if not self._segments:
            return None

        elapsed_total = now_ms - (self._first_buffered_ms if self._first_buffered_ms is not None else now_ms)
        if (
            action is TurnAction.COMMIT
            or len(self._segments) >= self._config.max_segments
            or elapsed_total >= self._config.max_wait_ms
        ):
            return self.flush()
        return None

    def poll_timeout(self, now_ms: int) -> str | None:
        """Flush buffered text if eagerness silence timeout or max_wait_ms has elapsed."""
        if not self._segments or self._last_updated_ms is None or self._first_buffered_ms is None:
            return None
        merged = self.pending_text
        timeout_ms = self._config.timeout_for(merged)
        since_last = now_ms - self._last_updated_ms
        since_first = now_ms - self._first_buffered_ms
        if since_last >= timeout_ms or since_first >= self._config.max_wait_ms:
            return self.flush()
        return None

    def flush(self) -> str | None:
        """Drain and return the merged pending text, or ``None`` if empty."""
        if not self._segments:
            return None
        merged = merge_transcript_segments(self._segments)
        self.clear()
        return merged or None

    def clear(self) -> None:
        self._segments.clear()
        self._first_buffered_ms = None
        self._last_updated_ms = None
