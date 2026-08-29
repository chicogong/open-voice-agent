import asyncio

import pytest

from open_voice_agent.runtime.events import RoundEventType, RoundState
from open_voice_agent.runtime.session import EmptyTranscriptError, SessionRuntime
from open_voice_agent.testing import CollectingAudioSink, FakeASR, FakeLLM, FakeTTS


async def wait_for_state(runtime: SessionRuntime, state: RoundState) -> None:
    for _ in range(100):
        active = runtime.controller.active_round
        if active is not None and active.state is state:
            return
        await asyncio.sleep(0.001)
    raise AssertionError(f"runtime did not reach {state.value}")


def make_runtime(
    *,
    transcript: str = "hello",
    chunks: list[str] | None = None,
    asr_delay_s: float = 0.0,
    llm_delay_s: float = 0.0,
    tts_delay_s: float = 0.0,
    ignore_tts_cancellation: bool = False,
) -> tuple[SessionRuntime, CollectingAudioSink]:
    sink = CollectingAudioSink()
    runtime = SessionRuntime(
        "session-1",
        asr=FakeASR(transcript, delay_s=asr_delay_s),
        llm=FakeLLM(chunks if chunks is not None else ["hi", " there"], delay_s=llm_delay_s),
        tts=FakeTTS(delay_s=tts_delay_s, ignore_cancellation_once=ignore_tts_cancellation),
        audio_sink=sink,
    )
    return runtime, sink


def test_normal_round_requires_playback_ack_for_played_history() -> None:
    async def scenario() -> None:
        runtime, sink = make_runtime()
        result = await runtime.start_round("round-1", b"pcm")

        assert runtime.controller.get_round("round-1").state is RoundState.COMPLETED  # type: ignore[union-attr]
        assert result.transcript == "hello"
        assert result.response_text == "hi there"
        assert result.playback.generated_frames == 1
        assert result.playback.sent_frames == 1
        assert result.playback.played_frames == 0
        assert len(sink.frames) == 1

        final = runtime.acknowledge_played("round-1", sink.frames[0].frame_id)
        assert final.played_text == "hi there"
        assert final.played_ms == 100

    asyncio.run(scenario())


def test_interrupt_during_asr_cancels_only_the_active_round() -> None:
    async def scenario() -> None:
        runtime, sink = make_runtime(asr_delay_s=10)
        task = runtime.start_round("round-1", b"pcm")
        await wait_for_state(runtime, RoundState.TRANSCRIBING)

        report = await runtime.interrupt_active(reason="barge_in")
        with pytest.raises(asyncio.CancelledError):
            await task

        assert report.requested == 1
        assert report.pending == 0
        assert runtime.controller.get_round("round-1").state is RoundState.INTERRUPTED  # type: ignore[union-attr]
        assert runtime.playback.snapshot("round-1").interrupted is True
        assert sink.frames == []

    asyncio.run(scenario())


def test_late_tts_frame_after_interruption_is_rejected() -> None:
    async def scenario() -> None:
        sink = CollectingAudioSink()
        tts = FakeTTS(delay_s=10, ignore_cancellation_once=True)
        runtime = SessionRuntime(
            "session-1",
            asr=FakeASR("hello"),
            llm=FakeLLM(["hi", " there"]),
            tts=tts,
            audio_sink=sink,
        )
        task = runtime.start_round("round-1", b"pcm")
        for _ in range(100):
            if tts.calls:
                break
            await asyncio.sleep(0.001)
        else:
            raise AssertionError("runtime did not start TTS")

        report = await runtime.interrupt_active(reason="barge_in")
        result = await task

        assert report.completed == 1
        assert result.playback.sent_frames == 0
        assert sink.frames == []
        assert runtime.controller.stale_event_count == 1
        assert runtime.controller.events[-1].type is RoundEventType.STALE_EVENT_REJECTED

    asyncio.run(scenario())


def test_three_interruptions_do_not_contaminate_fourth_round() -> None:
    async def scenario() -> None:
        runtime, sink = make_runtime(llm_delay_s=10)

        for index in range(1, 4):
            task = runtime.start_round(f"round-{index}", b"pcm")
            await wait_for_state(runtime, RoundState.THINKING)
            await runtime.interrupt_active()
            with pytest.raises(asyncio.CancelledError):
                await task

        runtime._llm.delay_s = 0  # type: ignore[attr-defined]
        result = await runtime.start_round("round-4", b"pcm")

        assert result.response_text == "hi there"
        assert [frame.round_id for frame in sink.frames] == ["round-4"]
        assert runtime.controller.get_round("round-4").state is RoundState.COMPLETED  # type: ignore[union-attr]

    asyncio.run(scenario())


def test_empty_transcript_and_provider_error_fail_the_round() -> None:
    async def scenario() -> None:
        empty_runtime, _ = make_runtime(transcript="  ")
        with pytest.raises(EmptyTranscriptError):
            await empty_runtime.start_round("round-empty", b"pcm")
        assert empty_runtime.controller.get_round("round-empty").state is RoundState.FAILED  # type: ignore[union-attr]

        sink = CollectingAudioSink()
        failed_runtime = SessionRuntime(
            "session-2",
            asr=FakeASR("hello"),
            llm=FakeLLM(["unused"], error_after=0),
            tts=FakeTTS(),
            audio_sink=sink,
        )
        with pytest.raises(RuntimeError, match="fake LLM failure"):
            await failed_runtime.start_round("round-failed", b"pcm")
        event = failed_runtime.controller.events[-1]
        assert event.type is RoundEventType.ROUND_FAILED
        assert event.data["stage"] == "llm"

    asyncio.run(scenario())


def test_close_interrupts_active_round_and_prevents_new_work() -> None:
    async def scenario() -> None:
        runtime, _ = make_runtime(asr_delay_s=10)
        task = runtime.start_round("round-1", b"pcm")
        await wait_for_state(runtime, RoundState.TRANSCRIBING)

        report = await runtime.close()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert report.requested == 1
        assert runtime.is_closed is True
        assert (await runtime.close()).requested == 0
        with pytest.raises(RuntimeError, match="closed"):
            runtime.start_round("round-2", b"pcm")

    asyncio.run(scenario())


def test_external_task_cancellation_is_reflected_in_round_state() -> None:
    async def scenario() -> None:
        runtime, _ = make_runtime(asr_delay_s=10)
        task = runtime.start_round("round-1", b"pcm")
        await wait_for_state(runtime, RoundState.TRANSCRIBING)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task
        assert runtime.controller.get_round("round-1").state is RoundState.INTERRUPTED  # type: ignore[union-attr]

    asyncio.run(scenario())
