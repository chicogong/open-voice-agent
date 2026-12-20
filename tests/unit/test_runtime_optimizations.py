from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from open_voice_agent import (
    AgentProviders,
    AgentSession,
    AgentSessionConfig,
    AgentSessionReplay,
    AudioFrame,
    DynamicBargeIn,
    FaultProfile,
    LocalRuleTurnEngine,
    ReplayUtterance,
    ScenarioTurn,
    SessionEvent,
    SessionScenarioRunner,
    TurnAction,
    TurnDecisionEvent,
    TurnPolicy,
    TurnPolicyRejectedEvent,
)
from open_voice_agent.asr import ThreadedAsyncAsrAdapter, TranscriptUpdate
from open_voice_agent.runtime.providers import (
    CancellationMode,
    ConversationTurn,
    ProviderCapabilities,
    ProviderStage,
)
from open_voice_agent.vad.frame import PCM_FRAME_BYTES, PCM_SAMPLE_RATE, PcmFrame


class RecordingLlmProvider:
    capabilities = ProviderCapabilities(
        stage=ProviderStage.LLM,
        streaming_input=False,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
    )

    def __init__(self, chunks_by_call: list[list[str]], *, chunk_delay_s: float = 0.0) -> None:
        self._chunks_by_call = chunks_by_call
        self._chunk_delay_s = chunk_delay_s
        self.received_histories: list[tuple[ConversationTurn, ...]] = []
        self._call_index = 0

    async def stream(self, transcript: str) -> AsyncIterator[str]:
        async for chunk in self.stream_conversation((), transcript):
            yield chunk

    async def stream_conversation(
        self,
        history: tuple[ConversationTurn, ...],
        transcript: str,
    ) -> AsyncIterator[str]:
        del transcript
        self.received_histories.append(history)
        idx = min(self._call_index, len(self._chunks_by_call) - 1)
        self._call_index += 1
        for text in self._chunks_by_call[idx]:
            if self._chunk_delay_s > 0:
                await asyncio.sleep(self._chunk_delay_s)
            yield text


class ControlledTtsProvider:
    capabilities = ProviderCapabilities(
        stage=ProviderStage.TTS,
        streaming_input=False,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
        sample_rates=(24_000,),
    )

    def __init__(self, *, frame_delay_s: float = 0.02) -> None:
        self._frame_delay_s = frame_delay_s
        self.frame_sent_event = asyncio.Event()
        self._counter = 0

    async def synthesize(self, text: str, *, round_id: str) -> AsyncIterator[AudioFrame]:
        self._counter += 1
        frame = AudioFrame(
            round_id=round_id,
            frame_id=f"f-{self._counter}",
            payload=b"\x01\x02",
            duration_ms=200,
            text=text,
        )
        yield frame
        self.frame_sent_event.set()
        if self._frame_delay_s > 0:
            await asyncio.sleep(self._frame_delay_s)


class FakeStreamingTtsStream:
    def __init__(self, round_id: str, *, frame_delay_s: float = 0.02) -> None:
        self._round_id = round_id
        self._frame_delay_s = frame_delay_s
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self.pushed_chunks: list[str] = []
        self.cancelled = False
        self.closed = False
        self._counter = 0

    async def send_text(self, text: str) -> None:
        self.pushed_chunks.append(text)
        await self._queue.put(text)

    async def flush(self) -> None:
        await self._queue.put(None)

    async def frames(self) -> AsyncIterator[AudioFrame]:
        while not self.cancelled:
            item = await self._queue.get()
            if item is None or self.cancelled:
                break
            self._counter += 1
            yield AudioFrame(
                round_id=self._round_id,
                frame_id=f"stream-f{self._counter}",
                payload=b"\x01\x02",
                duration_ms=120,
                text=item,
            )
            if self._frame_delay_s > 0:
                await asyncio.sleep(self._frame_delay_s)

    async def cancel(self) -> None:
        self.cancelled = True
        await self._queue.put(None)

    async def aclose(self) -> None:
        self.closed = True


class FakeStreamingInputTtsProvider:
    capabilities = ProviderCapabilities(
        stage=ProviderStage.TTS,
        streaming_input=True,
        streaming_output=True,
        cancellation=CancellationMode.NATIVE,
        sample_rates=(24_000,),
    )

    def __init__(self, *, frame_delay_s: float = 0.02) -> None:
        self._frame_delay_s = frame_delay_s
        self.streams: list[FakeStreamingTtsStream] = []

    async def open_stream(self, *, round_id: str) -> FakeStreamingTtsStream:
        stream = FakeStreamingTtsStream(round_id, frame_delay_s=self._frame_delay_s)
        self.streams.append(stream)
        return stream


class FakeSyncAsrStream:
    def __init__(self) -> None:
        self.reset_count = 0
        self._chunks: list[int] = []

    def accept(self, frame: PcmFrame) -> TranscriptUpdate | None:
        self._chunks.append(len(frame.data))
        return TranscriptUpdate(text=f"partial-{len(self._chunks)}", is_final=False)

    def finish(self) -> TranscriptUpdate | None:
        return TranscriptUpdate(text="hello async asr", is_final=True)

    def reset(self) -> None:
        self.reset_count += 1


class FakeSyncAsrProvider:
    capabilities = ProviderCapabilities(
        stage=ProviderStage.ASR,
        streaming_input=True,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
        sample_rates=(PCM_SAMPLE_RATE,),
    )

    def __init__(self) -> None:
        self.streams: list[FakeSyncAsrStream] = []

    def create_stream(self) -> FakeSyncAsrStream:
        stream = FakeSyncAsrStream()
        self.streams.append(stream)
        return stream


def _make_pcm_frame(seq: int) -> PcmFrame:
    return PcmFrame(sequence=seq, data=b"\x00" * PCM_FRAME_BYTES)


async def _noop_emit(event: SessionEvent) -> None:
    del event


def test_interrupted_turn_reconciles_only_played_text_into_history() -> None:
    async def scenario() -> None:
        s1 = "First sentence!"
        s2 = "Second sentence should never be played!"
        llm = RecordingLlmProvider(
            [
                [f"{s1} ", s2],
                ["Got it, switching topics."],
            ]
        )
        tts = ControlledTtsProvider(frame_delay_s=0.1)
        sent_frames: list[AudioFrame] = []

        async def on_audio(frame: AudioFrame) -> None:
            sent_frames.append(frame)

        session = AgentSession.from_config(
            AgentSessionConfig(session_id="hist-reconcile"),
            AgentProviders(llm=llm, tts=tts),
            emit=_noop_emit,
            emit_audio=on_audio,
        )

        turn1 = await session.start_turn("Tell me a long story.")
        await asyncio.wait_for(tts.frame_sent_event.wait(), timeout=2.0)
        assert len(sent_frames) >= 1
        first_frame = sent_frames[0]
        await session.acknowledge_playback_started(turn1, first_frame.frame_id)
        await session.acknowledge_played(turn1, first_frame.frame_id)

        await session.interrupt(reason="user_barge_in")
        await session.wait_turn(turn1)

        assert session.conversation_history == (
            ConversationTurn(user="Tell me a long story.", assistant=f"{s1} [interrupted]"),
        )

        turn2 = await session.start_turn("Actually stop.")
        await session.wait_turn(turn2)
        assert llm.received_histories[1] == (
            ConversationTurn(user="Tell me a long story.", assistant=f"{s1} [interrupted]"),
        )
        await session.close()

    asyncio.run(scenario())


def test_interrupted_turn_without_played_audio_or_when_disabled_omits_assistant_history() -> None:
    async def scenario() -> None:
        llm = RecordingLlmProvider([["First sentence. ", "Second sentence."]])
        tts = ControlledTtsProvider(frame_delay_s=0.1)

        async def discard_audio(frame: AudioFrame) -> None:
            del frame

        session_unplayed = AgentSession.from_config(
            AgentSessionConfig(session_id="hist-unplayed"),
            AgentProviders(llm=llm, tts=tts),
            emit=_noop_emit,
            emit_audio=discard_audio,
        )
        turn_id = await session_unplayed.start_turn("Hello")
        await asyncio.wait_for(tts.frame_sent_event.wait(), timeout=2.0)
        await session_unplayed.interrupt(reason="early_barge_in")
        await session_unplayed.wait_turn(turn_id)
        assert session_unplayed.conversation_history == ()
        await session_unplayed.close()

        tts2 = ControlledTtsProvider(frame_delay_s=0.1)
        frames: list[AudioFrame] = []

        async def on_audio(frame: AudioFrame) -> None:
            frames.append(frame)

        session_disabled = AgentSession.from_config(
            AgentSessionConfig(
                session_id="hist-disabled",
                turn_policy=TurnPolicy(record_interrupted_played_history=False),
            ),
            AgentProviders(llm=RecordingLlmProvider([["First sentence. ", "Second sentence."]]), tts=tts2),
            emit=_noop_emit,
            emit_audio=on_audio,
        )
        turn_id2 = await session_disabled.start_turn("Hello")
        await asyncio.wait_for(tts2.frame_sent_event.wait(), timeout=2.0)
        await session_disabled.acknowledge_playback_started(turn_id2, frames[0].frame_id)
        await session_disabled.acknowledge_played(turn_id2, frames[0].frame_id)
        await session_disabled.interrupt(reason="barge_in")
        await session_disabled.wait_turn(turn_id2)
        assert session_disabled.conversation_history == ()
        await session_disabled.close()

    asyncio.run(scenario())


def test_evaluate_turn_distinguishes_backchannel_echo_policy_and_real_barge_in() -> None:
    async def scenario() -> None:
        events: list[SessionEvent] = []
        s1 = "Gravity pulls objects together!"
        s2 = "This second sentence gets cancelled!"
        tts = ControlledTtsProvider(frame_delay_s=0.15)
        frames: list[AudioFrame] = []

        async def on_event(event: SessionEvent) -> None:
            events.append(event)

        async def on_audio(frame: AudioFrame) -> None:
            frames.append(frame)

        session = AgentSession.from_config(
            AgentSessionConfig(session_id="turn-engine-test"),
            AgentProviders(
                llm=RecordingLlmProvider([[f"{s1} ", s2]]),
                tts=tts,
            ),
            emit=on_event,
            emit_audio=on_audio,
            turn_engine=LocalRuleTurnEngine(),
        )

        turn_id = await session.start_turn("Explain gravity.")
        await asyncio.wait_for(tts.frame_sent_event.wait(), timeout=2.0)
        assert session.is_assistant_speaking

        # 1. Backchannel should not interrupt
        d_back = await session.evaluate_turn(now_ms=1000, speech_active=True, transcript="嗯嗯")
        assert d_back.action is TurnAction.BACKCHANNEL
        assert session.active_turn_id == turn_id

        # 2. Echo should be ignored
        d_echo = await session.evaluate_turn(now_ms=1200, speech_active=True, echo_likely=True, transcript="gravity")
        assert d_echo.action is TurnAction.IGNORE
        assert session.active_turn_id == turn_id

        # Silence gap resets barge-in grace timer
        await session.evaluate_turn(now_ms=1350, speech_active=False)

        # 3. Sustained real speech (>=220ms) should interrupt
        await session.acknowledge_playback_started(turn_id, frames[0].frame_id)
        await session.acknowledge_played(turn_id, frames[0].frame_id)
        d_wait = await session.evaluate_turn(now_ms=1500, speech_active=True, transcript="等等")
        assert d_wait.action is TurnAction.WAIT
        d_int = await session.evaluate_turn(now_ms=1760, speech_active=True, transcript="等等换个问题")
        assert d_int.action is TurnAction.INTERRUPT
        await session.wait_turn(turn_id)
        await session.wait_event_sink_idle()

        decision_events = [e for e in events if isinstance(e, TurnDecisionEvent)]
        assert [e.action for e in decision_events] == ["backchannel", "ignore", "wait", "wait", "interrupt"]
        assert session.conversation_history[-1].assistant == f"{s1} [interrupted]"
        await session.close()

    asyncio.run(scenario())


def test_evaluate_turn_respects_allow_speech_interruptions_false() -> None:
    async def scenario() -> None:
        events: list[SessionEvent] = []
        tts = ControlledTtsProvider(frame_delay_s=0.12)

        async def on_event(event: SessionEvent) -> None:
            events.append(event)

        async def discard_audio(frame: AudioFrame) -> None:
            del frame

        session = AgentSession.from_config(
            AgentSessionConfig(
                session_id="no-barge-in",
                turn_policy=TurnPolicy(allow_speech_interruptions=False),
            ),
            AgentProviders(
                llm=RecordingLlmProvider([["First sentence. ", "Second sentence."]]),
                tts=tts,
            ),
            emit=on_event,
            emit_audio=discard_audio,
            turn_engine=LocalRuleTurnEngine(),
        )
        turn_id = await session.start_turn("Speak continuously.")
        await asyncio.wait_for(tts.frame_sent_event.wait(), timeout=2.0)

        await session.evaluate_turn(now_ms=1000, speech_active=True, transcript="stop")
        directive = await session.evaluate_turn(now_ms=1300, speech_active=True, transcript="stop now")
        assert directive.action is TurnAction.INTERRUPT
        assert session.active_turn_id == turn_id

        await session.wait_turn(turn_id)
        await session.wait_event_sink_idle()
        assert any(isinstance(e, TurnPolicyRejectedEvent) for e in events)
        await session.close()

    asyncio.run(scenario())


def test_async_asr_adapter_and_replay_and_sync_guard() -> None:
    async def scenario() -> None:
        sync_asr = FakeSyncAsrProvider()
        async_asr = ThreadedAsyncAsrAdapter(sync_asr)
        llm = RecordingLlmProvider([["Async ASR reply."]])

        session = AgentSession.from_config(
            AgentSessionConfig(session_id="async-asr-test"),
            AgentProviders(asr=async_asr, llm=llm),
            emit=_noop_emit,
        )
        replay = AgentSessionReplay(session)
        result = await replay.run(
            ReplayUtterance(
                pre_roll=(_make_pcm_frame(0),),
                frames=(_make_pcm_frame(1), _make_pcm_frame(2)),
            )
        )
        assert result.response_text == "Async ASR reply."
        assert sync_asr.streams[0].reset_count >= 1

        # Calling sync methods on an active async ASR stream should raise clearly
        await session.start_utterance()
        with pytest.raises(RuntimeError, match="accept_audio_async"):
            session.accept_audio(_make_pcm_frame(3))
        with pytest.raises(RuntimeError, match="finish_utterance_async"):
            session.finish_utterance()

        await session.close()
        assert sync_asr.streams[-1].reset_count >= 1

    asyncio.run(scenario())


def test_streaming_input_tts_receives_incremental_chunks_and_cancels_on_barge_in() -> None:
    async def scenario() -> None:
        streaming_tts = FakeStreamingInputTtsProvider(frame_delay_s=0.05)
        llm = RecordingLlmProvider(
            [["Chunk one ", "Chunk two ", "Chunk three ", "Chunk four"]],
            chunk_delay_s=0.02,
        )
        received_frames: list[AudioFrame] = []
        first_frame_ready = asyncio.Event()

        async def on_audio(frame: AudioFrame) -> None:
            received_frames.append(frame)
            first_frame_ready.set()

        session = AgentSession.from_config(
            AgentSessionConfig(session_id="stream-tts-test"),
            AgentProviders(llm=llm, tts=streaming_tts),
            emit=_noop_emit,
            emit_audio=on_audio,
        )

        turn_id = await session.start_turn("Stream to TTS directly.")
        await asyncio.wait_for(first_frame_ready.wait(), timeout=2.0)
        await session.acknowledge_playback_started(turn_id, received_frames[0].frame_id)
        await session.acknowledge_played(turn_id, received_frames[0].frame_id)

        await session.interrupt(reason="stream_barge_in")
        await session.wait_turn(turn_id)

        assert len(streaming_tts.streams) == 1
        stream = streaming_tts.streams[0]
        assert stream.cancelled is True
        assert stream.closed is True
        assert stream.pushed_chunks[0] == "Chunk one "
        assert session.conversation_history[-1].assistant == "Chunk one [interrupted]"
        await session.close()

    asyncio.run(scenario())


def test_session_scenario_runner_multi_turn_dynamic_barge_in_and_faults() -> None:
    async def scenario() -> None:
        llm = RecordingLlmProvider(
            [
                ["Alpha sentence! ", "Beta sentence!"],
                ["First part! ", "Second part! ", "Third part!"],
                ["Understood, continuing cleanly!"],
            ]
        )
        tts = ControlledTtsProvider(frame_delay_s=0.04)
        audio_sink: list[AudioFrame] = []

        async def on_audio(frame: AudioFrame) -> None:
            audio_sink.append(frame)

        session = AgentSession.from_config(
            AgentSessionConfig(session_id="scenario-runner-test"),
            AgentProviders(llm=llm, tts=tts),
            emit=_noop_emit,
            emit_audio=on_audio,
            turn_engine=LocalRuleTurnEngine(),
        )

        runner = SessionScenarioRunner(session, audio_sink=audio_sink)
        report = await runner.run(
            [
                ScenarioTurn(
                    user_transcript="Explain step one.",
                    barge_in=DynamicBargeIn(
                        after_played_frames=1,
                        speech_ms=80,
                        transcript="嗯嗯",
                        expected_action=TurnAction.BACKCHANNEL,
                    ),
                ),
                ScenarioTurn(
                    user_transcript="Explain step two in detail.",
                    barge_in=DynamicBargeIn(
                        after_played_frames=1,
                        speech_ms=260,
                        transcript="停一下换话题",
                        expected_action=TurnAction.INTERRUPT,
                    ),
                    faults=FaultProfile(ack_delay_ms=5),
                ),
                ScenarioTurn(user_transcript="Let's talk about testing."),
            ]
        )

        assert report.passed is True, report.failures
        assert report.stale_event_count == 0
        assert len(report.turns) == 3
        assert report.turns[0].barge_in_action is TurnAction.BACKCHANNEL
        assert report.turns[0].playback.interrupted is False
        assert report.turns[1].barge_in_action is TurnAction.INTERRUPT
        assert report.turns[1].playback.interrupted is True
        assert report.turns[1].cancel_latency_ms is not None
        assert report.turns[1].cancel_latency_ms < 500.0
        assert report.conversation_history[0] == ConversationTurn(
            user="Explain step one.",
            assistant="Alpha sentence! Beta sentence!",
        )
        assert report.conversation_history[1] == ConversationTurn(
            user="Explain step two in detail.",
            assistant="First part! [interrupted]",
        )
        assert report.conversation_history[2] == ConversationTurn(
            user="Let's talk about testing.",
            assistant="Understood, continuing cleanly!",
        )
        await session.close()

    asyncio.run(scenario())
