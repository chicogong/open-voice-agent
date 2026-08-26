import asyncio

import pytest

from open_voice_agent.asr import StreamingAsrFactoryAdapter, TranscriptUpdate
from open_voice_agent.runtime import (
    AgentSession,
    AssistantTextEvent,
    CancellationMode,
    PlaybackStateEvent,
    ProviderBinding,
    ProviderCapabilities,
    ProviderLifecycleManager,
    ProviderLifecycleState,
    ProviderStage,
    RoundEventType,
    RoundState,
    SessionErrorEvent,
    SessionEvent,
)
from open_voice_agent.testing import FakeLLM, FakeTTS
from open_voice_agent.vad.frame import PCM_FRAME_BYTES, PcmFrame


async def wait_until_idle(session: AgentSession) -> None:
    for _ in range(100):
        if session.active_turn_id is None:
            await session.wait_event_sink_idle()
            return
        await asyncio.sleep(0)
    raise AssertionError("session did not become idle")


def test_agent_session_owns_streaming_asr_utterance_state_and_preroll() -> None:
    streams = []

    class RecordingStream:
        def __init__(self) -> None:
            self.sequences: list[int] = []
            self.finished = False

        def accept(self, frame: PcmFrame) -> TranscriptUpdate | None:
            self.sequences.append(frame.sequence)
            if len(self.sequences) == 2:
                return TranscriptUpdate("你", is_final=False)
            return None

        def finish(self) -> TranscriptUpdate:
            self.finished = True
            return TranscriptUpdate("你好", is_final=True)

        def reset(self) -> None:
            self.sequences.clear()
            self.finished = False

    def create_stream() -> RecordingStream:
        stream = RecordingStream()
        streams.append(stream)
        return stream

    async def scenario() -> None:
        async def emit(_: dict[str, object]) -> None:
            pass

        session = AgentSession(
            "asr-session",
            asr=StreamingAsrFactoryAdapter(create_stream),
            llm=None,
            emit=emit,
        )
        await session.warmup()
        pre_roll = (
            PcmFrame(sequence=0, data=bytes(PCM_FRAME_BYTES)),
            PcmFrame(sequence=1, data=bytes(PCM_FRAME_BYTES)),
        )

        started = await session.start_utterance(pre_roll)
        middle = session.accept_audio(PcmFrame(sequence=2, data=bytes(PCM_FRAME_BYTES)))
        final = session.finish_utterance()

        assert started.utterance_id == 1
        assert started.interrupted_turn_id is None
        assert [(item.text, item.is_final) for item in started.transcripts] == [("你", False)]
        assert middle is None
        assert final is not None
        assert (final.utterance_id, final.text, final.is_final) == (1, "你好", True)
        assert streams[0].sequences == [0, 1, 2]
        assert streams[0].finished is True
        assert session.accept_audio(pre_roll[0]) is None
        assert started.turn_id == 1
        assert [event.type for event in session.controller.events] == [
            RoundEventType.ROUND_STARTED,
            RoundEventType.TRANSCRIPTION_STARTED,
            RoundEventType.TRANSCRIPT_FINAL,
            RoundEventType.ROUND_COMPLETED,
        ]

    asyncio.run(scenario())


def test_agent_session_attributes_streaming_asr_failure_to_asr_stage() -> None:
    class BrokenStream:
        def accept(self, frame: PcmFrame) -> TranscriptUpdate | None:
            raise RuntimeError(f"decoder rejected frame {frame.sequence}")

        def finish(self) -> TranscriptUpdate | None:
            return None

        def reset(self) -> None:
            pass

    async def scenario() -> None:
        async def emit(_: dict[str, object]) -> None:
            pass

        session = AgentSession(
            "asr-failure",
            asr=StreamingAsrFactoryAdapter(BrokenStream),
            llm=FakeLLM(["unused"]),
            emit=emit,
        )
        await session.warmup()

        started = await session.start_utterance()
        with pytest.raises(RuntimeError, match="decoder rejected frame 7"):
            session.accept_audio(PcmFrame(sequence=7, data=bytes(PCM_FRAME_BYTES)))

        assert started.turn_id == 1
        snapshot = session.controller.get_round("asr-failure:turn-1")
        assert snapshot is not None
        assert snapshot.state is RoundState.FAILED
        assert session.controller.events[-1].data == {
            "stage": "asr",
            "error": "decoder rejected frame 7",
        }
        assert session.active_turn_id is None

    asyncio.run(scenario())


def test_agent_session_owns_round_state_streaming_and_playback() -> None:
    async def scenario() -> None:
        messages: list[SessionEvent] = []
        audio = []

        async def emit(message: SessionEvent) -> None:
            messages.append(message)

        async def emit_audio(frame) -> None:
            audio.append(frame)

        session = AgentSession(
            "session-1",
            llm=FakeLLM(["第一句。", "第二句。"]),
            tts=FakeTTS(duration_ms=120),
            emit=emit,
            emit_audio=emit_audio,
        )
        await session.warmup()

        turn_id = await session.start_turn("问题")
        await wait_until_idle(session)

        round_snapshot = session.controller.get_round("session-1:turn-1")
        assert turn_id == 1
        assert round_snapshot is not None
        assert round_snapshot.state is RoundState.COMPLETED
        assert [event.type for event in session.controller.events] == [
            RoundEventType.ROUND_STARTED,
            RoundEventType.TRANSCRIPT_FINAL,
            RoundEventType.FIRST_AUDIO,
            RoundEventType.ROUND_COMPLETED,
        ]
        assert len(audio) == 2
        await session.acknowledge_played(turn_id, audio[0].frame_id)
        played = await session.acknowledge_played(turn_id, audio[1].frame_id)
        await session.wait_event_sink_idle()
        assert played.played_text == "第一句。第二句。"
        assert any(isinstance(message, PlaybackStateEvent) and message.played_frames == 2 for message in messages)

    asyncio.run(scenario())


def test_agent_session_one_hundred_turns_leave_no_session_tasks() -> None:
    async def scenario() -> None:
        async def emit(_: dict[str, object]) -> None:
            pass

        session = AgentSession(
            "session-repeat",
            llm=FakeLLM(["done"]),
            emit=emit,
        )
        await session.warmup()

        completed_turns: list[int] = []
        for index in range(100):
            turn_id = await session.start_turn(f"question {index}")
            assert await session.wait_turn(turn_id) == "done"
            completed_turns.append(turn_id)

        assert completed_turns == list(range(1, 101))
        assert session.active_turn_id is None

        await session.close()
        leaked = [
            task.get_name()
            for task in asyncio.all_tasks()
            if task is not asyncio.current_task() and not task.done() and task.get_name().startswith("agent-session")
        ]
        assert leaked == []

    asyncio.run(scenario())


def test_agent_session_passes_bounded_completed_turns_as_conversation_context() -> None:
    async def scenario() -> None:
        async def emit(_: dict[str, object]) -> None:
            pass

        llm = FakeLLM(["海豚"])
        session = AgentSession(
            "conversation",
            llm=llm,
            emit=emit,
            conversation_history_turns=1,
        )
        await session.warmup()

        first = await session.start_turn("记住暗号是海豚")
        await session.wait_turn(first)
        second = await session.start_turn("暗号是什么？")
        await session.wait_turn(second)
        third = await session.start_turn("再说一次")
        await session.wait_turn(third)

        assert llm.calls[0] == "记住暗号是海豚"
        assert "用户：记住暗号是海豚" in llm.calls[1]
        assert "助手：海豚" in llm.calls[1]
        assert "当前用户：暗号是什么？" in llm.calls[1]
        assert "记住暗号是海豚" not in llm.calls[2]
        assert "当前用户：再说一次" in llm.calls[2]

    asyncio.run(scenario())


def test_agent_session_interrupts_only_the_active_turn() -> None:
    class SlowLlm:
        capabilities = FakeLLM.capabilities

        def __init__(self) -> None:
            self.cancelled = 0

        async def stream(self, transcript: str):
            try:
                yield transcript
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                self.cancelled += 1
                raise

    async def scenario() -> None:
        provider = SlowLlm()

        async def emit(_: dict[str, object]) -> None:
            pass

        session = AgentSession("session-2", llm=provider, emit=emit)
        await session.warmup()
        turn_id = await session.start_turn("hello")
        await asyncio.sleep(0)
        await asyncio.sleep(0)

        interrupted = await session.interrupt(reason="barge_in")

        snapshot = session.controller.get_round("session-2:turn-1")
        assert interrupted == turn_id
        assert provider.cancelled == 1
        assert snapshot is not None
        assert snapshot.state is RoundState.INTERRUPTED
        assert session.controller.events[-1].data == {"reason": "barge_in"}
        assert session.active_turn_id is None

    asyncio.run(scenario())


def test_late_provider_chunk_after_interruption_is_rejected() -> None:
    class CancellationIgnoringLlm:
        capabilities = FakeLLM.capabilities

        async def stream(self, transcript: str):
            yield transcript
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                yield "stale"

    async def scenario() -> None:
        messages: list[SessionEvent] = []

        async def emit(message: SessionEvent) -> None:
            messages.append(message)

        session = AgentSession("session-stale", llm=CancellationIgnoringLlm(), emit=emit)
        await session.warmup()
        await session.start_turn("accepted")
        while not any(isinstance(message, AssistantTextEvent) and message.delta == "accepted" for message in messages):
            await asyncio.sleep(0)

        await session.interrupt(reason="barge_in")

        assert not any(isinstance(message, AssistantTextEvent) and message.delta == "stale" for message in messages)
        assert session.controller.stale_event_count == 1
        assert session.controller.events[-1].type is RoundEventType.STALE_EVENT_REJECTED
        assert session.controller.events[-1].data == {"source": "llm"}

    asyncio.run(scenario())


def test_agent_session_reports_tts_failure_on_the_tts_stage() -> None:
    class BrokenTts:
        capabilities = FakeTTS.capabilities

        async def synthesize(self, text: str, *, round_id: str):
            if text and round_id:
                raise RuntimeError("tts offline")
            yield None

    async def scenario() -> None:
        messages: list[SessionEvent] = []

        async def emit(message: SessionEvent) -> None:
            messages.append(message)

        async def emit_audio(_) -> None:
            pass

        session = AgentSession(
            "session-3",
            llm=FakeLLM(["回答。"]),
            tts=BrokenTts(),
            emit=emit,
            emit_audio=emit_audio,
        )
        await session.warmup()
        await session.start_turn("问题")
        await wait_until_idle(session)

        snapshot = session.controller.get_round("session-3:turn-1")
        assert snapshot is not None
        assert snapshot.state is RoundState.FAILED
        assert any(
            isinstance(message, SessionErrorEvent)
            and message.stage is ProviderStage.TTS
            and message.message == "provider operation failed"
            and message.turn_id == 1
            and message.round_id == "session-3:turn-1"
            for message in messages
        )
        assert session.controller.events[-1].data["stage"] == "tts"

    asyncio.run(scenario())


def test_tts_failure_cancels_a_still_streaming_llm_without_leaking_a_task() -> None:
    class SlowLlm:
        capabilities = FakeLLM.capabilities

        def __init__(self) -> None:
            self.cancelled = False

        async def stream(self, transcript: str):
            try:
                yield f"{transcript}。"
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                self.cancelled = True
                raise

    class BrokenTts:
        capabilities = FakeTTS.capabilities

        async def synthesize(self, text: str, *, round_id: str):
            if text and round_id:
                raise RuntimeError("early tts failure")
            yield None

    async def scenario() -> None:
        provider = SlowLlm()
        messages: list[SessionEvent] = []

        async def emit(message: SessionEvent) -> None:
            messages.append(message)

        async def emit_audio(_) -> None:
            pass

        session = AgentSession(
            "session-supervision",
            llm=provider,
            tts=BrokenTts(),
            emit=emit,
            emit_audio=emit_audio,
        )
        await session.warmup()
        await session.start_turn("回答")
        await asyncio.wait_for(_wait_for_failure(session), timeout=1)
        await session.wait_event_sink_idle()

        snapshot = session.controller.get_round("session-supervision:turn-1")
        assert snapshot is not None
        assert snapshot.state is RoundState.FAILED
        assert provider.cancelled is True
        assert session.active_turn_id is None
        assert any(
            isinstance(message, SessionErrorEvent)
            and message.stage is ProviderStage.TTS
            and message.message == "provider operation failed"
            for message in messages
        )

    async def _wait_for_failure(session: AgentSession) -> None:
        while session.controller.active_round is not None:
            await asyncio.sleep(0)

    asyncio.run(scenario())


def test_shared_lifecycle_warms_once_and_is_not_closed_by_connections() -> None:
    class WarmLlm:
        capabilities = ProviderCapabilities(
            stage=ProviderStage.LLM,
            streaming_input=False,
            streaming_output=True,
            cancellation=CancellationMode.COOPERATIVE,
            warmup=True,
        )

        def __init__(self) -> None:
            self.warmups = 0

        async def warmup(self) -> None:
            self.warmups += 1

        async def stream(self, transcript: str):
            yield transcript

    async def scenario() -> None:
        provider = WarmLlm()
        lifecycle = ProviderLifecycleManager((ProviderBinding(ProviderStage.LLM, provider),))

        async def emit(_: dict[str, object]) -> None:
            pass

        first = AgentSession("first", llm=provider, emit=emit, provider_lifecycle=lifecycle)
        second = AgentSession("second", llm=provider, emit=emit, provider_lifecycle=lifecycle)
        await asyncio.gather(first.warmup(), second.warmup())
        await asyncio.gather(first.close(), second.close())

        assert provider.warmups == 1
        assert lifecycle.state is ProviderLifecycleState.READY
        await lifecycle.aclose()
        assert lifecycle.state is ProviderLifecycleState.CLOSED

    asyncio.run(scenario())


def test_owned_provider_is_warmed_and_closed_with_session() -> None:
    class OwnedLlm:
        capabilities = ProviderCapabilities(
            stage=ProviderStage.LLM,
            streaming_input=False,
            streaming_output=True,
            cancellation=CancellationMode.COOPERATIVE,
            warmup=True,
            async_close=True,
        )

        def __init__(self) -> None:
            self.events: list[str] = []

        async def warmup(self) -> None:
            self.events.append("warmup")

        async def aclose(self) -> None:
            self.events.append("close")

        async def stream(self, transcript: str):
            yield transcript

    async def scenario() -> None:
        provider = OwnedLlm()

        async def emit(_: dict[str, object]) -> None:
            pass

        session = AgentSession("owned", llm=provider, emit=emit, own_providers=True)
        with pytest.raises(RuntimeError, match="requires warmup"):
            await session.start_turn("too early")

        await session.warmup()
        await session.close()
        await session.close()

        assert provider.events == ["warmup", "close"]
        with pytest.raises(RuntimeError, match="closed"):
            await session.start_turn("too late")

    asyncio.run(scenario())
