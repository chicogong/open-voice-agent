"""Unit tests for CER/WER, numeric exact-match, percentile stats, and EOT accuracy suite."""

from __future__ import annotations

from open_voice_agent.evaluation.accuracy_bench import (
    DEFAULT_EOT_CASES,
    EotCase,
    char_error_rate,
    classify_eot_prediction,
    evaluate_eot_suite,
    extract_numbers,
    numeric_exact_match_rate,
    percentile_summary,
    word_error_rate,
)
from open_voice_agent.runtime.smart_turn import EotObservation, LinguisticEotPredictor


def test_cer_wer_and_numeric_exact_match() -> None:
    assert char_error_rate("你好，世界！", "你好世界") == 0.0
    assert char_error_rate("", "") == 0.0
    assert char_error_rate("", "abc") == 1.0
    assert 0.0 < char_error_rate("今天天气不错", "今天天气很好") < 1.0

    assert word_error_rate("Hello, world!", "hello world") == 0.0
    assert word_error_rate("", "") == 0.0
    assert word_error_rate("", "hi") == 1.0
    assert word_error_rate("latency is 350 ms", "latency is 360 ms") == 0.25

    assert extract_numbers("Price is 1,280.50 RMB in 2026") == ("1280.50", "2026")
    assert numeric_exact_match_rate([("no numbers", "none")]) == 1.0
    assert (
        numeric_exact_match_rate(
            [
                ("价格 128 元", "Price is 128 RMB"),
                ("延迟 350 毫秒", "latency 400 ms"),
            ]
        )
        == 0.5
    )


def test_percentile_summary_and_eot_suite() -> None:
    assert percentile_summary([]) == {"count": 0, "p50_ms": None, "p95_ms": None, "max_ms": None}
    stats = percentile_summary([100.0, 200.0, 300.0, 400.0, 1000.0])
    assert stats == {"count": 5, "p50_ms": 300.0, "p95_ms": 1000.0, "max_ms": 1000.0}

    assert classify_eot_prediction(0.2, 0.8, 0.1) == "backchannel"
    assert classify_eot_prediction(0.3, 0.1, 0.7) == "hesitation"
    assert classify_eot_prediction(0.8, 0.1, 0.2) == "complete"
    assert classify_eot_prediction(0.2, 0.1, 0.2) == "hesitation"

    report = evaluate_eot_suite(LinguisticEotPredictor(), DEFAULT_EOT_CASES)
    assert report.total == len(DEFAULT_EOT_CASES)
    assert report.accuracy >= 0.9

    # Mismatch path recorded cleanly
    bad_case = EotCase(
        "force_mismatch",
        EotObservation("嗯嗯", False, 100, 200, True, False, False),
        "complete",
    )
    bad_report = evaluate_eot_suite(LinguisticEotPredictor(), (bad_case,))
    assert bad_report.correct == 0 and len(bad_report.mismatches) == 1


def test_append_jsonl_record(tmp_path: object) -> None:
    import json
    from pathlib import Path

    from open_voice_agent.evaluation.accuracy_bench import append_jsonl_record

    out = Path(str(tmp_path)) / "nested" / "runs.jsonl"
    append_jsonl_record(out, {"turn": 1, "first_audio_ms": 343.3})
    append_jsonl_record(out, {"turn": 2, "first_audio_ms": 403.5})
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2 and rows[0]["turn"] == 1 and rows[1]["first_audio_ms"] == 403.5
