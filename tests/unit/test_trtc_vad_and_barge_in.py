"""Unit tests for Silero ONNX session caching, DynamicSilenceConfig, and non-interruptible turns."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from open_voice_agent.runtime.agent_session import AgentSession
from open_voice_agent.runtime.events import (
    AssistantTextEvent,
    SessionEvent,
    TurnPolicyRejectedEvent,
)
from open_voice_agent.runtime.providers import (
    CancellationMode,
    ProviderCapabilities,
    ProviderStage,
)
from open_voice_agent.vad import (
    AdaptiveVadConfig,
    AdaptiveVadPolicy,
    DynamicSilenceConfig,
    PcmFrame,
    SileroVadOnnx,
    VadEventType,
    clear_silero_session_cache,
    preload_silero_session,
)
from open_voice_agent.vad.frame import PCM_SAMPLES_PER_FRAME


def _loud_frame(seq: int) -> PcmFrame:
    data = (12_000).to_bytes(2, "little", signed=True) * PCM_SAMPLES_PER_FRAME
    return PcmFrame(data=data, sequence=seq)


def _silent_frame(seq: int) -> PcmFrame:
    data = b"\x00\x00" * PCM_SAMPLES_PER_FRAME
    return PcmFrame(data=data, sequence=seq)


def test_dynamic_silence_config_interpolation_and_clamping() -> None:
    cfg = DynamicSilenceConfig(
        points=((1000, -25.0), (4000, 0.0), (8000, 50.0)),
        min_silence_ms=320,
        max_silence_ms=1280,
        enable_grow=True,
        enable_shrink=True,
    )
    # Short speech (<= 1000ms) -> -25% of 640ms = 480ms = 15 frames
    assert cfg.window_frames(640, 640) == 15
    # Mid speech (4000ms) -> 0% of 640ms = 640ms = 20 frames
    assert cfg.window_frames(640, 4000) == 20
    # Interpolated (6000ms) -> +25% of 640ms = 800ms = 25 frames
    assert cfg.window_frames(640, 6000) == 25
    # Long speech (>= 8000ms) -> +50% of 640ms = 960ms = 30 frames
    assert cfg.window_frames(640, 10000) == 30

    # Grow-only mode suppresses shrinking below base
    grow_only = DynamicSilenceConfig(
        points=((1000, -50.0), (8000, 50.0)),
        min_silence_ms=320,
        max_silence_ms=1280,
        enable_grow=True,
        enable_shrink=False,
    )
    assert grow_only.window_frames(640, 500) == 20
    assert grow_only.window_frames(640, 9000) == 30


def test_adaptive_vad_policy_dynamic_silence_adapts_by_speech_length() -> None:
    dyn = DynamicSilenceConfig(
        points=((320, -50.0), (1600, 50.0)),
        min_silence_ms=320,
        max_silence_ms=960,
        enable_grow=True,
        enable_shrink=True,
    )
    cfg = AdaptiveVadConfig(
        start_window_ms=96,
        start_ratio=0.6,
        end_silence_ms=640,
        min_speech_ms=160,
        dynamic_silence=dyn,
    )

    def _silence_frames_until_end(active_frames: int) -> int:
        policy = AdaptiveVadPolicy(cfg)
        seq = 0
        started = False
        for _ in range(active_frames):
            ev = policy.process(_loud_frame(seq), 0.95)
            seq += 1
            if ev is not None and ev.type is VadEventType.SPEECH_START:
                started = True
        assert started
        for silence_count in range(1, 41):
            ev = policy.process(_silent_frame(seq), 0.05)
            seq += 1
            if ev is not None and ev.type is VadEventType.SPEECH_END:
                return silence_count
        raise AssertionError("SPEECH_END was not emitted")

    short_silence = _silence_frames_until_end(active_frames=6)
    long_silence = _silence_frames_until_end(active_frames=55)
    assert short_silence < 20 < long_silence


def test_silero_onnx_session_cache_reuses_session_with_isolated_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    created: list[str] = []

    class _FakeOptions:
        inter_op_num_threads = 0
        intra_op_num_threads = 0

    class _FakeSession:
        def __init__(self, path: str, **_kwargs: Any) -> None:
            self.path = path
            created.append(path)

    class _FakeOrt:
        SessionOptions = _FakeOptions
        InferenceSession = _FakeSession

    import sys

    clear_silero_session_cache()
    monkeypatch.setitem(sys.modules, "onnxruntime", _FakeOrt)
    model_file = tmp_path / "silero_v6.onnx"
    model_file.write_bytes(b"fake")

    try:
        preloaded = preload_silero_session(model_file)
        first = SileroVadOnnx(model_file)
        second = SileroVadOnnx(model_file)
        uncached = SileroVadOnnx(model_file, use_session_cache=False)

        assert first._session is preloaded
        assert second._session is preloaded
        assert uncached._session is not preloaded
        assert first._state is not second._state
        assert len(created) == 2
    finally:
        clear_silero_session_cache()


class _SlowGateLlm:
    capabilities = ProviderCapabilities(
        stage=ProviderStage.LLM,
        streaming_input=False,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
    )

    def __init__(self) -> None:
        self.release_first = asyncio.Event()
        self.prompts: list[str] = []

    async def stream(self, prompt: str) -> AsyncIterator[str]:
        self.prompts.append(prompt)
        yield f"reply:{prompt}"
        if len(self.prompts) == 1:
            await self.release_first.wait()
        yield "!"


def test_non_interruptible_turn_protects_barge_in_and_queues_transcript() -> None:
    async def _run() -> None:
        events: list[SessionEvent] = []
        llm = _SlowGateLlm()
        session = AgentSession(session_id="test-protected", llm=llm, emit=events.append)

        turn_1 = await session.start_turn("welcome announcement", interruptible=False)
        await asyncio.sleep(0.02)
        assert session.is_turn_interruptible is False

        # Normal interrupt is ignored while turn is non-interruptible
        assert await session.interrupt(reason="user_speech") is None
        assert session.active_turn_id == turn_1

        # Without queue_if_protected, start_turn rejects cleanly
        with pytest.raises(RuntimeError, match="non-interruptible"):
            await session.start_turn("override attempt")
        await asyncio.sleep(0.01)
        assert any(isinstance(ev, TurnPolicyRejectedEvent) for ev in events)

        # With queue_if_protected=True, transcript is queued instead of dropped
        queued_return = await session.start_turn("follow up question", queue_if_protected=True)
        assert queued_return == turn_1
        assert session.queued_transcripts == ("follow up question",)

        # Release the protected turn -> queued transcript auto-runs as next turn
        llm.release_first.set()
        await session.wait_turn(turn_1)
        for _ in range(50):
            if any(
                isinstance(ev, AssistantTextEvent) and ev.is_final and "follow up question" in ev.text
                for ev in events
            ):
                break
            await asyncio.sleep(0.02)

        assert any(
            isinstance(ev, AssistantTextEvent) and ev.is_final and "follow up question" in ev.text
            for ev in events
        )
        assert session.is_turn_interruptible is True
        await session.close()

    asyncio.run(_run())


def test_dynamic_silence_rejects_non_finite_percent() -> None:
    with pytest.raises(ValueError, match="finite"):
        DynamicSilenceConfig(points=((1000, float("nan")),))
    with pytest.raises(ValueError, match="finite"):
        DynamicSilenceConfig(points=((1000, float("inf")),))


def test_non_interruptible_queue_is_bounded_and_resets_on_close() -> None:
    async def _run() -> None:
        events: list[SessionEvent] = []
        llm = _SlowGateLlm()
        session = AgentSession(session_id="test-bounded", llm=llm, emit=events.append)

        await session.start_turn("protected intro", interruptible=False)
        await asyncio.sleep(0.01)
        for idx in range(20):
            await session.start_turn(f"msg-{idx}", queue_if_protected=True)

        assert len(session.queued_transcripts) == 16
        assert session.queued_transcripts[0] == "msg-4"
        assert session.queued_transcripts[-1] == "msg-19"

        await session.close()
        assert session.queued_transcripts == ()
        assert session.is_turn_interruptible is True

    asyncio.run(_run())
