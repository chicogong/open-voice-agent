import asyncio

import pytest

from open_voice_agent.llm.coordinator import StreamingTurnCoordinator
from open_voice_agent.runtime import (
    AssistantTextEvent,
    PlaybackStateEvent,
    ProviderStage,
    SessionErrorEvent,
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

        coordinator = StreamingTurnCoordinator(provider, emit)
        first = await coordinator.start("one")
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        second = await coordinator.start("two")
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        interrupted = await coordinator.interrupt()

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
        assert coordinator.active_turn_id is None

    asyncio.run(scenario())


def test_coordinator_streams_sentences_to_tts_and_accounts_for_playback() -> None:
    async def scenario() -> None:
        emitted = []
        audio = []

        async def emit(message):
            emitted.append(message)

        async def emit_audio(frame):
            audio.append(frame)

        tts = FakeTTS(duration_ms=120)
        coordinator = StreamingTurnCoordinator(
            FakeLLM(["第一句。第二", "句"]),
            emit,
            tts_provider=tts,
            emit_audio=emit_audio,
        )
        turn_id = await coordinator.start("问题")
        while coordinator.active_turn_id is not None:
            await asyncio.sleep(0)

        assert [text for _, text in tts.calls] == ["第一句。", "第二句"]
        assert len(audio) == 2
        sent = coordinator.playback.snapshot(f"browser-turn-{turn_id}")
        assert (sent.generated_frames, sent.sent_frames, sent.played_frames) == (2, 2, 0)
        await coordinator.acknowledge_played(turn_id, audio[0].frame_id)
        played = await coordinator.acknowledge_played(turn_id, audio[1].frame_id)
        await coordinator.wait_event_sink_idle()
        assert played.played_text == "第一句。第二句"
        playback = [item for item in emitted if isinstance(item, PlaybackStateEvent)][-1]
        assert playback.played_frames == 2
        latency = [item for item in emitted if isinstance(item, TurnLatencyEvent)][-1]
        assert "playback_first_ended" in latency.milestones_ms

    asyncio.run(scenario())


def test_coordinator_reports_first_token_sentence_audio_and_browser_start_once() -> None:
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

        coordinator = StreamingTurnCoordinator(
            FakeLLM(["第一", "句。"]),
            emit,
            tts_provider=FakeTTS(duration_ms=120),
            emit_audio=emit_audio,
            latency=TurnLatencyTracker(clock),
        )
        turn_id = await coordinator.start(
            "问题",
            initial_milestones={
                "speech_start": 900_000_000,
                "speech_end": 950_000_000,
                "asr_final": 970_000_000,
            },
        )
        while coordinator.active_turn_id is not None:
            await asyncio.sleep(0)
        await coordinator.acknowledge_playback_started(turn_id, audio[0].frame_id)
        await coordinator.acknowledge_playback_started(turn_id, audio[0].frame_id)
        await coordinator.wait_event_sink_idle()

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


def test_coordinator_requires_both_tts_and_audio_emitter() -> None:
    async def emit(message):
        pass

    with pytest.raises(ValueError, match="configured together"):
        StreamingTurnCoordinator(FakeLLM([]), emit, tts_provider=FakeTTS())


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

        coordinator = StreamingTurnCoordinator(
            FakeLLM(["完成。"]),
            emit,
            tts_provider=BrokenTts(),
            emit_audio=emit_audio,
        )
        await coordinator.start("问题")
        while coordinator.active_turn_id is not None:
            await asyncio.sleep(0)
        await coordinator.wait_event_sink_idle()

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

        coordinator = StreamingTurnCoordinator(BrokenLlm(), emit)
        await coordinator.start("hello")
        while coordinator.active_turn_id is not None:
            await asyncio.sleep(0)
        await coordinator.wait_event_sink_idle()
        assert any(
            isinstance(item, SessionErrorEvent)
            and item.stage is ProviderStage.LLM
            and item.message == "offline"
            for item in emitted
        )

    asyncio.run(scenario())
