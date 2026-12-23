"""Zero-dependency in-memory ring buffer for live screen/camera vision frames.

Frames are strictly kept in memory per WebSocket connection, never written to
disk, and cleared immediately when screen sharing stops or the socket closes.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from time import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from open_voice_agent.runtime.providers import ToolDefinition

ALLOWED_VISION_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})
ALLOWED_VISION_SOURCES = frozenset({"screen", "camera"})
MAX_VIDEO_FRAME_BASE64_CHARS = 384 * 1024
MAX_WS_MESSAGE_BYTES = 512 * 1024
_POINT_2D_RE = re.compile(r'"point_2d"\s*:\s*\[\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\]')


@dataclass(frozen=True, slots=True)
class ScreenPoint:
    """Normalized GUI grounding coordinate in the ``[0, 1000]`` frame used by Qwen3.5 / Qwen3-VL."""

    x: int
    y: int
    label: str = ""

    def __post_init__(self) -> None:
        if not 0 <= self.x <= 1000 or not 0 <= self.y <= 1000:
            raise ValueError("ScreenPoint coordinates must be in [0, 1000]")

    def to_pixels(self, width: int, height: int) -> tuple[int, int]:
        """Map normalized ``[0, 1000]`` coordinates to target screen/logical pixels."""
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        return round(self.x * width / 1000), round(self.y * height / 1000)


def parse_point_2d(text: str, *, label: str = "") -> ScreenPoint | None:
    """Extract the first normalized ``{"point_2d": [x, y]}`` coordinate from VLM output."""
    match = _POINT_2D_RE.search(text)
    if match is None:
        return None
    x, y = int(match.group(1)), int(match.group(2))
    if not 0 <= x <= 1000 or not 0 <= y <= 1000:
        return None
    return ScreenPoint(x=x, y=y, label=label)


def build_screen_point_tool(
    on_highlight: Callable[[ScreenPoint], Awaitable[None]],
) -> ToolDefinition:
    """Expose a zero-dependency LLM tool to highlight a screen element via an L1 overlay callback."""
    from open_voice_agent.runtime.providers import ToolDefinition

    async def _highlight(args: Mapping[str, Any]) -> str:
        raw_x = args.get("x")
        raw_y = args.get("y")
        label = str(args.get("label") or "").strip()
        if isinstance(raw_x, bool) or not isinstance(raw_x, (int, float)):
            return "Error: x must be a number in [0, 1000]."
        if isinstance(raw_y, bool) or not isinstance(raw_y, (int, float)):
            return "Error: y must be a number in [0, 1000]."
        try:
            point = ScreenPoint(x=round(float(raw_x)), y=round(float(raw_y)), label=label)
        except ValueError as err:
            return f"Error: {err}"
        await on_highlight(point)
        return f"Highlighted '{label or 'target'}' at ({point.x}, {point.y})."

    return ToolDefinition(
        name="highlight_screen_element",
        description=(
            "Draw a non-intrusive visual ring around a UI element on the user's screen "
            "using normalized [0, 1000] top-left coordinates."
        ),
        parameters={
            "type": "object",
            "properties": {
                "x": {"type": "integer", "description": "Normalized X coordinate (0-1000)."},
                "y": {"type": "integer", "description": "Normalized Y coordinate (0-1000)."},
                "label": {"type": "string", "description": "Short tooltip label for the target."},
            },
            "required": ["x", "y"],
        },
        handler=_highlight,
    )


def _now_ms() -> int:
    return int(time() * 1000)


@dataclass(frozen=True, slots=True)
class VisionFrame:
    """One sampled keyframe from a live browser screen-share or camera track."""

    mime_type: str
    data_base64: str
    captured_at_ms: int
    source: str = "screen"
    width: int = 0
    height: int = 0
    signature: str = ""

    def __post_init__(self) -> None:
        if self.mime_type not in ALLOWED_VISION_MIME_TYPES:
            raise ValueError(f"unsupported vision mime_type: {self.mime_type}")
        if self.source not in ALLOWED_VISION_SOURCES:
            raise ValueError(f"unsupported vision source: {self.source}")
        if not self.data_base64:
            raise ValueError("vision frame data must not be empty")
        if len(self.data_base64) > MAX_VIDEO_FRAME_BASE64_CHARS:
            raise ValueError(f"vision frame exceeds {MAX_VIDEO_FRAME_BASE64_CHARS} base64 chars")
        if self.captured_at_ms < 0:
            raise ValueError("captured_at_ms must be non-negative")
        if self.width < 0 or self.height < 0:
            raise ValueError("frame dimensions must be non-negative")

    @property
    def data_url(self) -> str:
        """OpenAI-compatible data URI for multimodal ``image_url`` messages."""
        return f"data:{self.mime_type};base64,{self.data_base64}"

    @property
    def approx_bytes(self) -> int:
        """Estimated decoded payload size in bytes."""
        return (len(self.data_base64) * 3) // 4


class LatestFrameBuffer:
    """Bounded in-memory sliding window keeping only the freshest distinct keyframes."""

    def __init__(
        self,
        *,
        max_frames: int = 4,
        max_age_ms: int = 30_000,
    ) -> None:
        if max_frames < 1:
            raise ValueError("max_frames must be positive")
        if max_age_ms <= 0:
            raise ValueError("max_age_ms must be positive")
        self._max_frames = max_frames
        self._max_age_ms = max_age_ms
        self._frames: deque[VisionFrame] = deque(maxlen=max_frames)
        self._accepted_frames = 0
        self._deduped_frames = 0

    def push(self, frame: VisionFrame) -> bool:
        """Append ``frame`` unless its non-empty signature matches the latest buffered frame.

        Returns ``True`` if stored, ``False`` if deduplicated.
        """
        if (
            frame.signature
            and self._frames
            and self._frames[-1].signature == frame.signature
            and self._frames[-1].source == frame.source
        ):
            # A forced refresh of a still screen is a new observation. Keep the
            # newest pixels too: small UI changes can collide in the luma hash.
            if frame.captured_at_ms >= self._frames[-1].captured_at_ms:
                self._frames[-1] = frame
            self._deduped_frames += 1
            return False
        self._frames.append(frame)
        self._accepted_frames += 1
        return True

    def latest(self, max_count: int = 2, *, now_ms: int | None = None) -> tuple[VisionFrame, ...]:
        """Return up to ``max_count`` fresh (non-expired) frames in chronological order."""
        if max_count <= 0 or not self._frames:
            return ()
        reference_ms = _now_ms() if now_ms is None else now_ms
        fresh = [f for f in self._frames if reference_ms - f.captured_at_ms <= self._max_age_ms]
        if not fresh:
            return ()
        return tuple(fresh[-max_count:])

    def clear(self) -> None:
        """Immediately drop all buffered frames from memory."""
        self._frames.clear()

    def status(self, *, attached_to_llm: bool = False) -> dict[str, int | bool | str | None]:
        """Return lightweight telemetry suitable for browser status badges."""
        last = self._frames[-1] if self._frames else None
        return {
            "sharing": last is not None,
            "buffered_frames": len(self._frames),
            "accepted_frames": self._accepted_frames,
            "deduped_frames": self._deduped_frames,
            "last_source": last.source if last is not None else None,
            "last_frame_bytes": last.approx_bytes if last is not None else 0,
            "attached_to_llm": attached_to_llm,
        }
