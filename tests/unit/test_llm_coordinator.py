import asyncio

import pytest

from open_voice_agent.llm.coordinator import StreamingTurnCoordinator
from open_voice_agent.testing.fakes import FakeLLM, FakeTTS


class ControlledLlm:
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
        assert [item["text"] for item in emitted if item["delta"]] == ["one:first", "two:first"]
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
        assert played.played_text == "第一句。第二句"
        assert emitted[-1]["played_frames"] == 2

    asyncio.run(scenario())


def test_coordinator_requires_both_tts_and_audio_emitter() -> None:
    async def emit(message):
        pass

    with pytest.raises(ValueError, match="configured together"):
        StreamingTurnCoordinator(FakeLLM([]), emit, tts_provider=FakeTTS())


def test_tts_error_is_reported_without_relabeling_it_as_llm_error() -> None:
    class BrokenTts:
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

        assert {"type": "error", "stage": "tts", "message": "synth failed"} in emitted
        assert not any(item.get("stage") == "llm" for item in emitted)

    asyncio.run(scenario())


def test_provider_error_is_sent_as_llm_error() -> None:
    class BrokenLlm:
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
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert emitted[-1] == {"type": "error", "stage": "llm", "message": "offline"}

    asyncio.run(scenario())
