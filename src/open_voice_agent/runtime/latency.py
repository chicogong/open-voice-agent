"""Provider-neutral turn milestone accounting and structured JSONL latency logging."""

from __future__ import annotations

import json
import logging
import math
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic_ns
from typing import Any

from open_voice_agent.runtime.events import TurnLatencyEvent

Clock = Callable[[], int]
_DEFAULT_LOGGER = logging.getLogger("open_voice_agent.latency")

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


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))
    return round(ordered[index], 3)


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


class TurnLatencyLogger:
    """Thread-safe structured JSONL + Python logger for per-turn latency events."""

    def __init__(
        self,
        log_path: Path | str | None = None,
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        self._log_path = Path(log_path) if log_path is not None else None
        self._logger = logger or _DEFAULT_LOGGER
        self._lock = threading.Lock()
        self._turns: dict[tuple[str, int], dict[str, Any]] = {}
        self._record_count = 0

    @property
    def log_path(self) -> Path | None:
        return self._log_path

    @property
    def record_count(self) -> int:
        with self._lock:
            return self._record_count

    def _append_jsonl(self, payload: Mapping[str, Any]) -> None:
        if self._log_path is None:
            return
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        with self._log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def record(
        self,
        event: TurnLatencyEvent,
        *,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record one ``TurnLatencyEvent`` update to JSONL and structured logger."""
        payload: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "event_type": "turn_latency",
            "session_id": event.session_id,
            "turn_id": event.turn_id,
            "round_id": event.round_id,
            "interrupted": event.interrupted,
            "milestones_ms": dict(event.milestones_ms),
            "durations_ms": dict(event.durations_ms),
        }
        if extra:
            payload["extra"] = dict(extra)
        with self._lock:
            self._turns[(event.session_id, event.turn_id)] = payload
            self._record_count += 1
            self._append_jsonl(payload)
        self._logger.info(
            "turn_latency session=%s turn=%s interrupted=%s durations_ms=%s",
            event.session_id,
            event.turn_id,
            event.interrupted,
            json.dumps(dict(event.durations_ms), ensure_ascii=False, sort_keys=True),
        )
        return payload

    def summary(self, *, session_id: str | None = None) -> dict[str, Any]:
        """Compute aggregate P50/P95 latency metrics across latest snapshots per turn."""
        with self._lock:
            entries = [
                entry
                for (sid, _), entry in self._turns.items()
                if session_id is None or sid == session_id
            ]
        metric_values: dict[str, list[float]] = {}
        interrupted_turns = 0
        for entry in entries:
            if entry.get("interrupted"):
                interrupted_turns += 1
            durations = entry.get("durations_ms", {})
            if isinstance(durations, Mapping):
                for key, value in durations.items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        metric_values.setdefault(str(key), []).append(float(value))
        percentiles = {
            metric: {
                "count": len(vals),
                "p50_ms": _percentile(vals, 0.5),
                "p95_ms": _percentile(vals, 0.95),
                "max_ms": round(max(vals), 3),
            }
            for metric, vals in sorted(metric_values.items())
        }
        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "event_type": "session_summary",
            "session_id": session_id,
            "total_turns": len(entries),
            "interrupted_turns": interrupted_turns,
            "metrics": percentiles,
        }

    def write_summary(self, *, session_id: str | None = None) -> dict[str, Any] | None:
        """Emit a ``session_summary`` JSONL line if any turns were recorded."""
        summary = self.summary(session_id=session_id)
        if summary["total_turns"] == 0:
            return None
        with self._lock:
            self._append_jsonl(summary)
        self._logger.info(
            "session_summary session=%s turns=%s interrupted=%s metrics=%s",
            session_id,
            summary["total_turns"],
            summary["interrupted_turns"],
            json.dumps(summary["metrics"], ensure_ascii=False, sort_keys=True),
        )
        return summary
