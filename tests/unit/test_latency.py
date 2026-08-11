from open_voice_agent.runtime.latency import TurnLatencyTracker


def test_latency_tracker_calculates_stage_durations_and_keeps_first_observation() -> None:
    tracker = TurnLatencyTracker(clock=lambda: 9_999_999_999)
    tracker.start(
        7,
        {
            "speech_start": 1_000_000_000,
            "speech_end": 1_500_000_000,
            "asr_final": 1_620_000_000,
        },
    )

    assert tracker.mark(7, "llm_first_text", 1_800_000_000) is not None
    assert tracker.mark(7, "llm_first_text", 2_000_000_000) is None
    snapshot = tracker.mark(7, "playback_first_started", 2_200_000_000)

    assert snapshot is not None
    message = snapshot.as_message()
    assert message["milestones_ms"]["llm_first_text"] == 800.0
    assert message["durations_ms"] == {
        "speech_ms": 500.0,
        "asr_finalize_ms": 120.0,
        "llm_ttft_ms": 180.0,
        "playback_start_ms": 700.0,
    }
    assert message["interrupted"] is False


def test_latency_tracker_reports_interrupted_turn_and_ignores_unknown_turn() -> None:
    tracker = TurnLatencyTracker(clock=lambda: 1_000_000)
    tracker.start(1)

    snapshot = tracker.mark(1, "turn_interrupted", 2_000_000)

    assert snapshot is not None
    assert snapshot.as_message()["interrupted"] is True
    assert tracker.mark(999, "llm_first_text") is None
