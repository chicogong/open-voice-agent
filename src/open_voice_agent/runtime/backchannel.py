"""Non-interrupting backchannel execution controller with ASR-cancel and cooldown."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BackchannelConfig:
    """Policy governing short backchannel acknowledgments (e.g. ``"嗯"``, ``"好的"``)."""

    enabled: bool = True
    cooldown_ms: int = 3000
    cues: tuple[str, ...] = ("嗯", "好的", "嗯嗯", "明白")
    cancel_on_user_speech: bool = True

    def __post_init__(self) -> None:
        if self.cooldown_ms < 0:
            raise ValueError("cooldown_ms must be non-negative")
        if not self.cues:
            raise ValueError("cues must not be empty")
        if any(not cue.strip() for cue in self.cues):
            raise ValueError("cues must contain non-empty strings")


@dataclass(frozen=True, slots=True)
class BackchannelCue:
    """Single emitted backchannel cue ready for short TTS/audio playback."""

    cue_id: int
    text: str
    triggered_at_ms: int


class BackchannelController:
    """Coordinate non-interrupting backchannel cues with cooldown and ASR-cancel."""

    __slots__ = (
        "_active_cue",
        "_cancelled_count",
        "_config",
        "_cue_index",
        "_last_triggered_at_ms",
        "_next_cue_id",
        "_triggered_count",
    )

    def __init__(self, config: BackchannelConfig | None = None) -> None:
        self._config = config or BackchannelConfig()
        self._active_cue: BackchannelCue | None = None
        self._last_triggered_at_ms: int | None = None
        self._next_cue_id = 1
        self._cue_index = 0
        self._triggered_count = 0
        self._cancelled_count = 0

    @property
    def config(self) -> BackchannelConfig:
        return self._config

    @property
    def active_cue(self) -> BackchannelCue | None:
        return self._active_cue

    @property
    def triggered_count(self) -> int:
        return self._triggered_count

    @property
    def cancelled_count(self) -> int:
        return self._cancelled_count

    def maybe_trigger(self, now_ms: int, *, assistant_speaking: bool) -> BackchannelCue | None:
        """Emit a short backchannel cue when idle and outside cooldown."""
        if not self._config.enabled or assistant_speaking or self._active_cue is not None:
            return None
        if (
            self._last_triggered_at_ms is not None
            and now_ms - self._last_triggered_at_ms < self._config.cooldown_ms
        ):
            return None
        text = self._config.cues[self._cue_index % len(self._config.cues)]
        self._cue_index += 1
        cue = BackchannelCue(
            cue_id=self._next_cue_id,
            text=text,
            triggered_at_ms=now_ms,
        )
        self._next_cue_id += 1
        self._active_cue = cue
        self._last_triggered_at_ms = now_ms
        self._triggered_count += 1
        return cue

    def on_user_speech_continued(self, now_ms: int) -> BackchannelCue | None:
        """Cancel an in-flight backchannel cue if the user continues speaking (ASR-cancel)."""
        del now_ms
        if not self._config.cancel_on_user_speech or self._active_cue is None:
            return None
        cancelled = self._active_cue
        self._active_cue = None
        self._cancelled_count += 1
        return cancelled

    def mark_completed(self, cue_id: int) -> bool:
        """Mark the active backchannel cue as finished playing."""
        if self._active_cue is None or self._active_cue.cue_id != cue_id:
            return False
        self._active_cue = None
        return True

    def reset(self) -> None:
        self._active_cue = None
        self._last_triggered_at_ms = None
