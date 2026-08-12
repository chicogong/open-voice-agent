"""Provider-neutral turn milestone accounting for latency diagnostics."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from time import monotonic_ns

from open_voice_agent.runtime.events import TurnLatencyEvent

Clock = Callable[[], int]

MILESTONE_PAIRS = {
    "speech_ms": ("speech_start", "speech_end"),
    "asr_finalize_ms": ("speech_end", "asr_final"),
    "llm_ttft_ms": ("asr_final", "llm_first_text"),
    "llm_first_sentence_ms": ("asr_final", "llm_first_sentence"),
    "tts_first_audio_ms": ("llm_first_sentence", "tts_first_audio"),
    "server_first_audio_ms": ("speech_end", "audio_first_sent"),
    "playback_start_ms": ("speech_end", "playback_first_started"),
    "playback_end_ms": ("speech_end", "playback_first_ended"),
}


@dataclass(frozen=True)
class TurnLatencySnapshot:
    """Immutable view of one turn's first-observed milestones."""

    turn_id: int
    origin_ns: int
    milestones_ns: Mapping[str, int]

    def as_event(self, *, session_id: str, round_id: str) -> TurnLatencyEvent:
        milestones_ms = {
            name: round((timestamp - self.origin_ns) / 1_000_000, 3)
            for name, timestamp in self.milestones_ns.items()
        }
        durations_ms = {
            label: round((self.milestones_ns[end] - self.milestones_ns[start]) / 1_000_000, 3)
            for label, (start, end) in MILESTONE_PAIRS.items()
            if start in self.milestones_ns and end in self.milestones_ns
        }
        return TurnLatencyEvent(
            session_id=session_id,
            turn_id=self.turn_id,
            round_id=round_id,
            milestones_ms=milestones_ms,
            durations_ms=durations_ms,
            interrupted="turn_interrupted" in self.milestones_ns,
        )


class TurnLatencyTracker:
    """Record each milestone once using a monotonic server clock."""

    def __init__(self, clock: Clock = monotonic_ns) -> None:
        self._clock = clock
        self._turns: dict[int, tuple[int, dict[str, int]]] = {}

    def start(
        self,
        turn_id: int,
        initial: Mapping[str, int] | None = None,
    ) -> TurnLatencySnapshot:
        values = dict(initial or {})
        origin_ns = values.get("speech_start")
        if origin_ns is None:
            origin_ns = min(values.values()) if values else self._clock()
        self._turns[turn_id] = (origin_ns, values)
        return self.snapshot(turn_id)

    def mark(self, turn_id: int, milestone: str, at_ns: int | None = None) -> TurnLatencySnapshot | None:
        turn = self._turns.get(turn_id)
        if turn is None:
            return None
        _, values = turn
        if milestone in values:
            return None
        values[milestone] = self._clock() if at_ns is None else at_ns
        return self.snapshot(turn_id)

    def snapshot(self, turn_id: int) -> TurnLatencySnapshot:
        origin_ns, values = self._turns[turn_id]
        return TurnLatencySnapshot(turn_id, origin_ns, dict(values))
