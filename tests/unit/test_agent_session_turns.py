"""Unit tests for AgentSession turn lifecycle, cancellation, playback, and errors."""

from __future__ import annotations

import asyncio

import pytest

from open_voice_agent.runtime import (
    AgentSession,
    AssistantTextEvent,
    PlaybackStateEvent,
    ProviderStage,
    SessionErrorEvent,
    SessionEventPrivacy,
    TurnLatencyEvent,
)
from open_voice_agent.runtime.latency import TurnLatencyTracker
from open_voice_agent.testing.fakes import FakeLLM, FakeTTS


class ControlledLlm:
    capabilities = FakeLLM.capabilities

    def __init__(self) -> None:
        self.cancelled = 0

    async def stream(self, transcript: str):
        try:
            yield f"{transcript}:first"
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise


def test_new_turn_cancels_old_generation_without_stale_chunks() -> None:
    async def scenario() -> None:
        provider = ControlledLlm()
        emitted = []

        async def emit(message):
            emitted.append(message)

        session = AgentSession("turn-test", llm=provider, emit=emit)
        first = await session.start_turn("one")
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        second = await session.start_turn("two")
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        interrupted = await session.interrupt()
        await session.wait_event_sink_idle()

        assert first == 1
        assert second > first
        assert interrupted == second
        assert provider.cancelled == 2
        assert [
            item.text
            for item in emitted
            if isinstance(item, AssistantTextEvent) and item.delta
        ] == [
            "one:first",
            "two:first",
        ]
        assert session.active_turn_id is None

    asyncio.run(scenario())


def test_session_streams_sentences_to_tts_and_accounts_for_playback() -> None:
    async def scenario() -> None:
        emitted = []
        audio = []

        async def emit(message):
            emitted.append(message)

        async def emit_audio(frame):
            audio.append(frame)

        tts = FakeTTS(duration_ms=120)
        session = AgentSession(
            "playback-test",
            llm=FakeLLM(["第一句。第二", "句"]),
            emit=emit,
            tts=tts,
            emit_audio=emit_audio,
            event_privacy=SessionEventPrivacy(include_played_text=True),
        )
        turn_id = await session.start_turn("问题")
        await session.wait_turn(turn_id)

        assert [text for _, text in tts.calls] == ["第一句。", "第二句"]
        assert len(audio) == 2
        round_id = session.round_id_for_turn(turn_id)
        sent = session.playback.snapshot(round_id)
        assert (sent.generated_frames, sent.sent_frames, sent.played_frames) == (2, 2, 0)
        await session.acknowledge_played(turn_id, audio[0].frame_id)
        played = await session.acknowledge_played(turn_id, audio[1].frame_id)
        await session.wait_event_sink_idle()
        assert played.played_text == "第一句。第二句"
        playback = [item for item in emitted if isinstance(item, PlaybackStateEvent)][-1]
        assert playback.played_frames == 2
        latency = [item for item in emitted if isinstance(item, TurnLatencyEvent)][-1]
        assert "playback_first_ended" in latency.milestones_ms

    asyncio.run(scenario())


def test_session_reports_first_token_sentence_audio_and_browser_start_once() -> None:
    async def scenario() -> None:
        emitted = []
        audio = []
        now = 1_000_000_000

        def clock() -> int:
            nonlocal now
            now += 10_000_000
            return now

        async def emit(message):
            emitted.append(message)

        async def emit_audio(frame):
            audio.append(frame)

        session = AgentSession(
            "latency-test",
            llm=FakeLLM(["第一", "句。"]),
            emit=emit,
            tts=FakeTTS(duration_ms=120),
            emit_audio=emit_audio,
            latency=TurnLatencyTracker(clock),
        )
        turn_id = await session.start_turn(
            "问题",
            initial_milestones={
                "speech_start": 900_000_000,
                "speech_end": 950_000_000,
                "asr_final": 970_000_000,
            },
        )
        await session.wait_turn(turn_id)
        await session.acknowledge_playback_started(turn_id, audio[0].frame_id)
        await session.acknowledge_playback_started(turn_id, audio[0].frame_id)
        await session.wait_event_sink_idle()

        latest = [item for item in emitted if isinstance(item, TurnLatencyEvent)][-1]
        assert set(latest.durations_ms) >= {
            "asr_finalize_ms",
            "llm_ttft_ms",
            "llm_first_sentence_ms",
            "tts_first_audio_ms",
            "server_first_audio_ms",
            "playback_start_ms",
        }
        start_reports = [
            item
            for item in emitted
            if isinstance(item, TurnLatencyEvent)
            and "playback_first_started" in item.milestones_ms
        ]
        assert len(start_reports) == 1

    asyncio.run(scenario())


def test_session_requires_both_tts_and_audio_emitter() -> None:
    async def emit(message):
        pass

    with pytest.raises(ValueError, match="configured together"):
        AgentSession("bad-config", llm=FakeLLM([]), emit=emit, tts=FakeTTS())


def test_tts_error_is_reported_without_relabeling_it_as_llm_error() -> None:
    class BrokenTts:
        capabilities = FakeTTS.capabilities

        async def synthesize(self, text, *, round_id):
            if text and round_id:
                raise RuntimeError("synth failed")
            yield None

    async def scenario() -> None:
        emitted = []

        async def emit(message):
            emitted.append(message)

        async def emit_audio(frame):
            pass

        session = AgentSession(
            "tts-err-test",
            llm=FakeLLM(["完成。"]),
            emit=emit,
            tts=BrokenTts(),
            emit_audio=emit_audio,
            event_privacy=SessionEventPrivacy(include_provider_error_message=True),
        )
        turn_id = await session.start_turn("问题")
        with pytest.raises(RuntimeError, match="synth failed"):
            await session.wait_turn(turn_id)
        await session.wait_event_sink_idle()

        assert any(
            isinstance(item, SessionErrorEvent)
            and item.stage is ProviderStage.TTS
            and item.message == "synth failed"
            for item in emitted
        )
        assert not any(
            isinstance(item, SessionErrorEvent) and item.stage is ProviderStage.LLM
            for item in emitted
        )

    asyncio.run(scenario())


def test_provider_error_is_sent_as_llm_error() -> None:
    class BrokenLlm:
        capabilities = FakeLLM.capabilities

        async def stream(self, transcript):
            if transcript:
                raise RuntimeError("offline")
            yield "unreachable"

    async def scenario() -> None:
        emitted = []

        async def emit(message):
            emitted.append(message)

        session = AgentSession(
            "llm-err-test",
            llm=BrokenLlm(),
            emit=emit,
            event_privacy=SessionEventPrivacy(include_provider_error_message=True),
        )
        turn_id = await session.start_turn("hello")
        with pytest.raises(RuntimeError, match="offline"):
            await session.wait_turn(turn_id)
        await session.wait_event_sink_idle()
        assert any(
            isinstance(item, SessionErrorEvent)
            and item.stage is ProviderStage.LLM
            and item.message == "offline"
            for item in emitted
        )

    asyncio.run(scenario())
