import pytest

from open_voice_agent.runtime.audio import AudioFrame
from open_voice_agent.runtime.playback import PlaybackInvariantError, PlaybackLedger


def frame(frame_id: str = "frame-1", *, round_id: str = "round-1", text: str = "hello") -> AudioFrame:
    return AudioFrame(round_id=round_id, frame_id=frame_id, payload=b"audio", duration_ms=120, text=text)


def test_ledger_distinguishes_generated_sent_and_played_audio() -> None:
    ledger = PlaybackLedger()
    first = frame()
    second = frame("frame-2", text=" world")

    ledger.record_generated(first)
    ledger.record_generated(second)
    ledger.record_sent("round-1", "frame-1")
    ledger.record_sent("round-1", "frame-2")
    ledger.acknowledge_played("round-1", "frame-1")

    snapshot = ledger.snapshot("round-1")
    assert (snapshot.generated_ms, snapshot.sent_ms, snapshot.played_ms) == (240, 240, 120)
    assert (snapshot.generated_frames, snapshot.sent_frames, snapshot.played_frames) == (2, 2, 1)
    assert snapshot.played_text == "hello"
    assert snapshot.interrupted is False


def test_acknowledgement_is_idempotent() -> None:
    ledger = PlaybackLedger()
    ledger.record_generated(frame())
    ledger.record_sent("round-1", "frame-1")

    ledger.acknowledge_played("round-1", "frame-1")
    ledger.acknowledge_played("round-1", "frame-1")

    assert ledger.snapshot("round-1").played_frames == 1


def test_ledger_rejects_invalid_event_order_and_duplicate_frames() -> None:
    ledger = PlaybackLedger()
    ledger.record_generated(frame())

    with pytest.raises(PlaybackInvariantError, match="was not sent"):
        ledger.acknowledge_played("round-1", "frame-1")
    with pytest.raises(PlaybackInvariantError, match="duplicate"):
        ledger.record_generated(frame())

    ledger.record_sent("round-1", "frame-1")
    with pytest.raises(PlaybackInvariantError, match="already sent"):
        ledger.record_sent("round-1", "frame-1")
    with pytest.raises(PlaybackInvariantError, match="unknown frame"):
        ledger.record_sent("round-1", "missing")


def test_interrupted_round_rejects_new_generated_or_sent_audio() -> None:
    ledger = PlaybackLedger()
    ledger.record_generated(frame())
    ledger.interrupt("round-1")

    with pytest.raises(PlaybackInvariantError, match="interrupted"):
        ledger.record_generated(frame("frame-2"))
    with pytest.raises(PlaybackInvariantError, match="interrupted"):
        ledger.record_sent("round-1", "frame-1")
    assert ledger.snapshot("round-1").interrupted is True


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"round_id": "", "frame_id": "frame", "duration_ms": 1}, "round_id"),
        ({"round_id": "round", "frame_id": "", "duration_ms": 1}, "frame_id"),
        ({"round_id": "round", "frame_id": "frame", "duration_ms": 0}, "duration_ms"),
        ({"round_id": "round", "frame_id": "frame", "duration_ms": 1, "sample_rate": 0}, "sample_rate"),
        ({"round_id": "round", "frame_id": "frame", "duration_ms": 1, "channels": 0}, "channels"),
        ({"round_id": "round", "frame_id": "frame", "duration_ms": 1, "sample_width": 0}, "sample_width"),
    ],
)
def test_audio_frame_validates_identity_and_duration(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        AudioFrame(payload=b"", **kwargs)  # type: ignore[arg-type]
