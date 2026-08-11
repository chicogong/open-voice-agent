"""Accounting for generated, sent, and confirmed-played audio."""

from __future__ import annotations

from dataclasses import dataclass

from open_voice_agent.runtime.audio import AudioFrame


class PlaybackInvariantError(RuntimeError):
    """Raised when playback events violate ordering or ownership."""


@dataclass(frozen=True, slots=True)
class PlaybackSnapshot:
    round_id: str
    generated_ms: int
    sent_ms: int
    played_ms: int
    generated_frames: int
    sent_frames: int
    played_frames: int
    played_text: str
    interrupted: bool


@dataclass(slots=True)
class _FrameRecord:
    frame: AudioFrame
    sent: bool = False
    played: bool = False


class PlaybackLedger:
    """Track what was produced, delivered, and actually acknowledged."""

    def __init__(self) -> None:
        self._rounds: dict[str, dict[str, _FrameRecord]] = {}
        self._interrupted: set[str] = set()

    def record_generated(self, frame: AudioFrame) -> None:
        if frame.round_id in self._interrupted:
            raise PlaybackInvariantError(f"round is interrupted: {frame.round_id}")
        records = self._rounds.setdefault(frame.round_id, {})
        if frame.frame_id in records:
            raise PlaybackInvariantError(f"duplicate frame: {frame.frame_id}")
        records[frame.frame_id] = _FrameRecord(frame=frame)

    def record_sent(self, round_id: str, frame_id: str) -> None:
        if round_id in self._interrupted:
            raise PlaybackInvariantError(f"round is interrupted: {round_id}")
        record = self._require_frame(round_id, frame_id)
        if record.sent:
            raise PlaybackInvariantError(f"frame already sent: {frame_id}")
        record.sent = True

    def acknowledge_played(self, round_id: str, frame_id: str) -> PlaybackSnapshot:
        record = self._require_frame(round_id, frame_id)
        if not record.sent:
            raise PlaybackInvariantError(f"frame was not sent: {frame_id}")
        record.played = True
        return self.snapshot(round_id)

    def require_sent(self, round_id: str, frame_id: str) -> None:
        record = self._require_frame(round_id, frame_id)
        if not record.sent:
            raise PlaybackInvariantError(f"frame was not sent: {frame_id}")

    def interrupt(self, round_id: str) -> None:
        self._interrupted.add(round_id)

    def snapshot(self, round_id: str) -> PlaybackSnapshot:
        records = tuple(self._rounds.get(round_id, {}).values())
        generated = tuple(record.frame for record in records)
        sent = tuple(record.frame for record in records if record.sent)
        played = tuple(record.frame for record in records if record.played)
        return PlaybackSnapshot(
            round_id=round_id,
            generated_ms=sum(frame.duration_ms for frame in generated),
            sent_ms=sum(frame.duration_ms for frame in sent),
            played_ms=sum(frame.duration_ms for frame in played),
            generated_frames=len(generated),
            sent_frames=len(sent),
            played_frames=len(played),
            played_text="".join(frame.text for frame in played),
            interrupted=round_id in self._interrupted,
        )

    def _require_frame(self, round_id: str, frame_id: str) -> _FrameRecord:
        try:
            return self._rounds[round_id][frame_id]
        except KeyError as error:
            raise PlaybackInvariantError(f"unknown frame: {round_id}/{frame_id}") from error
