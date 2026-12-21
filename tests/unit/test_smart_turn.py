"""Unit tests for on-device EOT predictors, SmartTurnEngine, and barge-in benchmark comparison."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from open_voice_agent import (
    EndOfTurnPredictor,
    EotObservation,
    EotPrediction,
    LinguisticEotPredictor,
    LocalRuleTurnEngine,
    OnnxEotPredictor,
    SmartTurnConfig,
    SmartTurnEngine,
    TurnAction,
    TurnDecisionEngine,
)
from open_voice_agent.evaluation import (
    ScenarioBenchmarkConfig,
    format_benchmark_markdown,
    run_scenario_benchmark,
)


def test_eot_prediction_and_smart_turn_config_validation() -> None:
    pred = EotPrediction(complete_probability=0.85, backchannel_probability=0.0, incomplete_pause_probability=0.1)
    assert pred.complete_probability == 0.85

    with pytest.raises(ValueError, match="complete_probability"):
        EotPrediction(complete_probability=1.2)
    with pytest.raises(ValueError, match="inference_ms"):
        EotPrediction(complete_probability=0.5, inference_ms=-1.0)
    with pytest.raises(ValueError, match="min_pause_commit_ms"):
        SmartTurnConfig(min_pause_commit_ms=0)
    with pytest.raises(ValueError, match="thinking_pause_grace_ms"):
        SmartTurnConfig(min_pause_commit_ms=500, thinking_pause_grace_ms=300)
    with pytest.raises(ValueError, match="semantic_commit_threshold"):
        SmartTurnConfig(semantic_commit_threshold=1.5)
    with pytest.raises(ValueError, match="incomplete_threshold"):
        SmartTurnConfig(incomplete_threshold=-0.1)

    rule_cfg = SmartTurnConfig(min_pause_commit_ms=480).as_rule_config()
    assert rule_cfg.min_pause_commit_ms == 480


def test_linguistic_eot_predictor_handles_complete_thinking_pause_and_backchannel() -> None:
    predictor = LinguisticEotPredictor()
    assert isinstance(predictor, EndOfTurnPredictor)

    empty = predictor.predict(
        EotObservation(
            transcript="   ",
            is_final=False,
            pause_ms=300,
            speech_ms=0,
            assistant_speaking=False,
            tool_running=False,
            echo_likely=False,
        )
    )
    assert empty.complete_probability == 0.0

    complete_zh = predictor.predict(
        EotObservation(
            transcript="帮我查一下上海集群的延迟。",
            is_final=True,
            pause_ms=260,
            speech_ms=1100,
            assistant_speaking=False,
            tool_running=False,
            echo_likely=False,
        )
    )
    assert complete_zh.complete_probability >= 0.85
    assert complete_zh.incomplete_pause_probability <= 0.1

    hesitation_zh = predictor.predict(
        EotObservation(
            transcript="我觉得这个架构主要是因为",
            is_final=False,
            pause_ms=650,
            speech_ms=1200,
            assistant_speaking=False,
            tool_running=False,
            echo_likely=False,
        )
    )
    assert hesitation_zh.incomplete_pause_probability >= 0.8
    assert hesitation_zh.complete_probability <= 0.25

    hesitation_en = predictor.predict(
        EotObservation(
            transcript="I think we should switch to WebRTC because",
            is_final=False,
            pause_ms=600,
            speech_ms=1400,
            assistant_speaking=False,
            tool_running=False,
            echo_likely=False,
        )
    )
    assert hesitation_en.incomplete_pause_probability >= 0.8

    backchannel = predictor.predict(
        EotObservation(
            transcript="嗯嗯",
            is_final=False,
            pause_ms=0,
            speech_ms=120,
            assistant_speaking=True,
            tool_running=False,
            echo_likely=False,
        )
    )
    assert backchannel.backchannel_probability >= 0.85


def test_smart_turn_prevents_thinking_pause_cutoff_vs_rule_engine() -> None:
    rule_engine = LocalRuleTurnEngine()
    smart_engine = SmartTurnEngine()
    assert isinstance(smart_engine, TurnDecisionEngine)

    for engine in (rule_engine, smart_engine):
        engine.begin_turn("s1", "r1", now_ms=0)
        engine.on_vad(100, speech_active=True)
        engine.on_transcript(900, "我觉得低延迟方案主要是因为", is_final=False)
        engine.on_vad(1000, speech_active=False)

    # At 600ms thinking pause (now_ms=1600): rule engine prematurely commits,
    # while SmartTurnEngine holds because of trailing hesitation ("因为").
    rule_dir = rule_engine.evaluate(1600)
    smart_dir = smart_engine.evaluate(1600)
    assert rule_dir.action is TurnAction.COMMIT
    assert smart_dir.action is TurnAction.WAIT
    assert smart_dir.reason == "thinking_pause_hold"

    # Once silence exceeds thinking_pause_grace_ms (1200ms -> now_ms=2250), SmartTurn commits safely.
    smart_after_grace = smart_engine.evaluate(2250)
    assert smart_after_grace.action is TurnAction.COMMIT


def test_smart_turn_fast_commit_on_complete_question() -> None:
    engine = SmartTurnEngine()
    engine.begin_turn("s-fast", "r-fast", now_ms=0)
    engine.on_vad(100, speech_active=True)
    engine.on_transcript(800, "现在几点了？", is_final=True)
    engine.on_vad(900, speech_active=False)

    # Fast commit at 250ms pause (< 500ms acoustic fallback threshold).
    directive = engine.evaluate(1150)
    assert directive.action is TurnAction.COMMIT
    assert directive.reason == "eot_semantic_turn_complete"
    assert engine.last_prediction is not None
    assert len(engine.inference_latencies_ms) == 1


def test_smart_turn_playback_invariants_and_audio_buffer() -> None:
    engine = SmartTurnEngine(config=SmartTurnConfig(max_audio_buffer_bytes=64))
    with pytest.raises(RuntimeError, match="begin_turn"):
        engine.evaluate(10)

    engine.begin_turn("s-inv", "r-inv", now_ms=0)
    engine.on_audio(b"\x01\x02" * 50, sample_rate=16_000)
    assert len(engine._audio_buffer) == 64

    with pytest.raises(ValueError, match="sample_rate"):
        engine.on_audio(b"\x00\x00", sample_rate=0)

    # Backlog protection
    assert engine.evaluate(10, input_backlogged=True).action is TurnAction.WAIT

    # Echo suppression during playback
    engine.on_assistant_state(20, speaking=True)
    engine.on_vad(20, speech_active=True, echo_likely=True)
    assert engine.evaluate(30).action is TurnAction.IGNORE

    # Backchannel during playback
    engine.on_vad(40, speech_active=False, echo_likely=False)
    engine.on_vad(50, speech_active=True, echo_likely=False)
    engine.on_transcript(120, "好的", is_final=False)
    assert engine.evaluate(150).action is TurnAction.BACKCHANNEL

    # Sustained real barge-in during playback
    engine.on_transcript(320, "先停一下换个话题", is_final=False)
    assert engine.evaluate(350).action is TurnAction.INTERRUPT


def test_onnx_eot_predictor_with_injected_session(tmp_path: Path) -> None:
    @dataclass
    class _FakeInput:
        name: str

    class _FakeSession:
        def __init__(self, output_value: Any) -> None:
            self._output = output_value
            self.last_feed: dict[str, Any] | None = None

        def get_inputs(self) -> list[_FakeInput]:
            return [_FakeInput(name="audio_window")]

        def run(self, output_names: Any, feed: dict[str, Any]) -> list[Any]:
            del output_names
            self.last_feed = feed
            return [self._output]

    fake_prob_session = _FakeSession([[0.91]])
    predictor = OnnxEotPredictor(
        tmp_path / "smart_turn_v3.onnx",
        feature_extractor=lambda obs: [[len(obs.transcript)]],
        session_factory=lambda _: fake_prob_session,
        model_name="smart-turn-v3-int8",
    )
    obs = EotObservation(
        transcript="帮我查一下",
        is_final=True,
        pause_ms=260,
        speech_ms=800,
        assistant_speaking=False,
        tool_running=False,
        echo_likely=False,
    )
    pred = predictor.predict(obs)
    assert pred.complete_probability == pytest.approx(0.91)
    assert pred.incomplete_pause_probability == pytest.approx(0.09)
    assert pred.model_name == "smart-turn-v3-int8"
    assert fake_prob_session.last_feed == {"audio_window": [[5]]}

    # Logit outside [0, 1] is converted via sigmoid
    logit_predictor = OnnxEotPredictor(
        tmp_path / "logit.onnx",
        feature_extractor=lambda _: [[0.0]],
        session_factory=lambda _: _FakeSession([[2.0]]),
    )
    logit_pred = logit_predictor.predict(obs)
    assert 0.85 < logit_pred.complete_probability < 0.90

    with pytest.raises(FileNotFoundError, match="ONNX EOT model not found"):
        OnnxEotPredictor(tmp_path / "missing.onnx")


def test_barge_in_stress_benchmark_compares_rule_and_smart_turn() -> None:
    async def scenario() -> None:
        rule_summary = await run_scenario_benchmark(
            ScenarioBenchmarkConfig(suite="barge-in-stress", runs=2, turn_engine="rule")
        )
        smart_summary = await run_scenario_benchmark(
            ScenarioBenchmarkConfig(suite="barge-in-stress", runs=2, turn_engine="smart-turn")
        )
        assert rule_summary.passed is True
        assert smart_summary.passed is True
        assert rule_summary.turn_engine == "rule"
        assert smart_summary.turn_engine == "smart-turn"
        assert smart_summary.backchannel_false_interrupt_rate == 0.0
        assert smart_summary.echo_false_interrupt_rate == 0.0
        assert smart_summary.stale_events_total == 0
        md = format_benchmark_markdown(smart_summary)
        assert "**Turn Engine**: `smart-turn`" in md

    asyncio.run(scenario())


def test_smart_turn_edge_cases_and_audio_feature_helpers(tmp_path: Path) -> None:
    from open_voice_agent.runtime.smart_turn import _default_audio_features, _sigmoid

    assert 0.1 < _sigmoid(-2.0) < 0.2
    assert isinstance(OnnxEotPredictor.is_available(), bool)

    predictor = LinguisticEotPredictor()
    short_partial = predictor.predict(
        EotObservation(
            transcript="我",
            is_final=False,
            pause_ms=100,
            speech_ms=150,
            assistant_speaking=False,
            tool_running=False,
            echo_likely=False,
        )
    )
    assert short_partial.incomplete_pause_probability >= 0.7

    final_no_punct = predictor.predict(
        EotObservation(
            transcript="查询上海集群状态",
            is_final=True,
            pause_ms=260,
            speech_ms=900,
            assistant_speaking=False,
            tool_running=False,
            echo_likely=False,
        )
    )
    assert final_no_punct.complete_probability >= 0.78

    # Exercise _default_audio_features for empty, short, and long PCM windows when numpy is installed.
    pytest.importorskip("numpy")
    empty_obs = EotObservation("", False, 0, 0, False, False, False, audio_pcm=b"")
    short_obs = EotObservation("", False, 0, 0, False, False, False, audio_pcm=b"\x00\x10" * 4)
    long_obs = EotObservation("", False, 0, 0, False, False, False, audio_pcm=b"\x00\x10" * 32)
    assert _default_audio_features(empty_obs, target_samples=16).shape == (1, 16)
    assert _default_audio_features(short_obs, target_samples=16).shape == (1, 16)
    assert _default_audio_features(long_obs, target_samples=16).shape == (1, 16)

    # ONNX scalar extraction & validation edge cases.
    import numpy as np

    assert OnnxEotPredictor._extract_scalar([np.array([[0.77]], dtype=np.float32)]) == pytest.approx(0.77, abs=1e-5)
    with pytest.raises(RuntimeError, match="no outputs"):
        OnnxEotPredictor._extract_scalar([])
    with pytest.raises(RuntimeError, match="empty output"):
        OnnxEotPredictor._extract_scalar([[]])

    class _NoInputsSession:
        def get_inputs(self) -> list[Any]:
            return []

    with pytest.raises(ValueError, match="no inputs"):
        OnnxEotPredictor(tmp_path / "empty.onnx", session_factory=lambda _: _NoInputsSession())

    # SmartTurnEngine input validation & remaining state branches.
    engine = SmartTurnEngine()
    with pytest.raises(ValueError, match="non-empty"):
        engine.begin_turn("", "r1", now_ms=0)
    with pytest.raises(ValueError, match="non-negative"):
        engine.begin_turn("s1", "r1", now_ms=-1)

    engine.begin_turn("s1", "r1", now_ms=100)
    engine.on_audio(b"", sample_rate=16_000)
    assert len(engine._audio_buffer) == 0

    with pytest.raises(ValueError, match="non-negative"):
        engine.on_vad(-1, speech_active=True)
    # Out-of-order VAD timestamp is safely ignored.
    engine.on_vad(50, speech_active=True)
    assert engine.evaluate(110).reason == "awaiting_pause_or_transcript"

    with pytest.raises(ValueError, match="non-negative"):
        engine.on_transcript(-1, "hi")
    with pytest.raises(ValueError, match="non-negative"):
        engine.evaluate(-1)

    # User speaking without assistant speaking -> WAIT("user_speaking")
    engine.on_vad(120, speech_active=True)
    assert engine.evaluate(150).reason == "user_speaking"

    # Assistant speaking during short grace window -> WAIT("barge_in_grace_window")
    engine.on_assistant_state(160, speaking=True)
    assert engine.evaluate(170).reason == "barge_in_grace_window"

    # External semantic signal overrides complete/backchannel probability
    engine.on_assistant_state(200, speaking=False)
    engine.on_vad(200, speech_active=False)
    engine.on_transcript(210, "好的知道了", is_final=False)
    engine.on_semantic(220, complete_probability=0.95, backchannel_probability=0.0)
    assert engine.evaluate(500).reason == "eot_semantic_turn_complete"
