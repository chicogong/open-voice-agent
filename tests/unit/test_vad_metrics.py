from open_voice_agent.evaluation import SpeechInterval, evaluate_vad_segments
from open_voice_agent.evaluation.vad_metrics import percentile, summarize_vad_quality
from open_voice_agent.vad.evaluation import VadSegment


def test_vad_metrics_report_coverage_false_starts_misses_and_endpoint_delay() -> None:
    metrics = evaluate_vad_segments(
        (
            SpeechInterval(start_ms=100, end_ms=500),
            SpeechInterval(start_ms=800, end_ms=1_000),
            SpeechInterval(start_ms=1_200, end_ms=1_400),
        ),
        (
            VadSegment(start_ms=50, end_ms=550),
            VadSegment(start_ms=850, end_ms=950),
            VadSegment(start_ms=1_500, end_ms=1_600),
        ),
    )

    assert metrics.reference_segments == 3
    assert metrics.detected_segments == 3
    assert metrics.reference_speech_ms == 800
    assert metrics.detected_speech_ms == 700
    assert metrics.overlap_ms == 500
    assert metrics.speech_coverage == 0.625
    assert metrics.false_positive_ms == 200
    assert metrics.false_starts == 1
    assert metrics.missed_segments == 1
    assert metrics.onset_delays_ms == (-50, 50)
    assert metrics.endpoint_delays_ms == (50, -50)
    assert metrics.as_dict()["false_starts"] == 1


def test_vad_metrics_support_labeled_negative_controls_and_nearest_rank() -> None:
    metrics = evaluate_vad_segments((), (VadSegment(start_ms=0, end_ms=32),))

    assert metrics.speech_coverage == 1.0
    assert metrics.false_positive_ms == 32
    assert metrics.false_starts == 1
    assert metrics.missed_segments == 0
    assert percentile((), 0.95) is None
    assert percentile((10, 20, 30, 40), 0.50) == 20.0
    assert percentile((10, 20, 30, 40), 0.95) == 40.0
    assert summarize_vad_quality(()) is None
