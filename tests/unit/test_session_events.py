import asyncio

import pytest

from open_voice_agent.runtime import (
    AgentProviders,
    AgentSession,
    AgentSessionConfig,
    AssistantTextEvent,
    PlaybackStateEvent,
    ProviderStage,
    RoundState,
    SessionErrorEvent,
    SessionEvent,
    SessionEventPrivacy,
    SessionLifecycleEvent,
    SessionLifecycleState,
    TurnCancelledEvent,
    TurnPolicy,
    TurnPolicyAction,
    TurnPolicyRejectedEvent,
    TurnStateEvent,
)
from open_voice_agent.testing import FakeLLM, FakeTTS


def test_session_event_sink_reports_lifecycle_turn_and_cancellation_in_order() -> None:
    class BlockingLlm(FakeLLM):
        async def stream(self, transcript: str):
            yield transcript
            await asyncio.sleep(60)

    async def scenario() -> None:
        events: list[SessionEvent] = []

        async def emit(event: SessionEvent) -> None:
            events.append(event)

        session = AgentSession.from_config(
            AgentSessionConfig("event-session"),
            AgentProviders(llm=BlockingLlm([])),
            emit=emit,
        )
        await session.warmup()
        await session.warmup()
        turn_id = await session.start_turn("hello")
        while not any(isinstance(event, AssistantTextEvent) and event.delta for event in events):
            await asyncio.sleep(0)
        await session.interrupt(reason="barge_in")
        await session.close()

        lifecycle = [event.state for event in events if isinstance(event, SessionLifecycleEvent)]
        states = [event.state for event in events if isinstance(event, TurnStateEvent)]
        cancelled = [event for event in events if isinstance(event, TurnCancelledEvent)]

        assert lifecycle == [SessionLifecycleState.READY, SessionLifecycleState.CLOSED]
        assert states == [RoundState.CREATED, RoundState.THINKING, RoundState.INTERRUPTED]
        assert [(event.turn_id, event.round_id, event.reason) for event in cancelled] == [
            (turn_id, "event-session:turn-1", "barge_in")
        ]
        assert events.index(cancelled[0]) < next(
            index
            for index, event in enumerate(events)
            if isinstance(event, TurnStateEvent) and event.state is RoundState.INTERRUPTED
        )

    asyncio.run(scenario())


def test_slow_sink_does_not_delay_provider_completion_and_sequences_fifo() -> None:
    async def scenario() -> None:
        release_sink = asyncio.Event()
        events: list[SessionEvent] = []

        async def slow_sink(event: SessionEvent) -> None:
            await release_sink.wait()
            events.append(event)

        session = AgentSession.from_config(
            AgentSessionConfig("slow-sink"),
            AgentProviders(llm=FakeLLM(["done"])),
            emit=slow_sink,
        )
        turn_id = await asyncio.wait_for(session.start_turn("hello"), timeout=0.1)
        assert await asyncio.wait_for(session.wait_turn(turn_id), timeout=0.1) == "done"
        second_turn = await asyncio.wait_for(session.start_turn("again"), timeout=0.1)
        assert await asyncio.wait_for(session.wait_turn(second_turn), timeout=0.1) == "done"
        assert events == []

        release_sink.set()
        await session.wait_event_sink_idle()
        assert [event.sequence for event in events] == list(range(1, len(events) + 1))
        assert len({event.sequence for event in events}) == len(events)
        await session.close()

    asyncio.run(scenario())


def test_failed_sink_is_classified_separately_from_provider_failure() -> None:
    async def scenario() -> None:
        async def failed_sink(_: SessionEvent) -> None:
            raise RuntimeError("analytics unavailable")

        session = AgentSession.from_config(
            AgentSessionConfig("failed-sink"),
            AgentProviders(llm=FakeLLM(["answer"])),
            emit=failed_sink,
        )
        turn_id = await session.start_turn("hello")
        assert await session.wait_turn(turn_id) == "answer"
        await session.wait_event_sink_idle()

        snapshot = session.controller.get_round("failed-sink:turn-1")
        assert snapshot is not None and snapshot.state is RoundState.COMPLETED
        assert session.event_sink_failures
        assert {failure.error_type for failure in session.event_sink_failures} == {
            "RuntimeError"
        }
        assert not any(
            event.state is RoundState.FAILED for event in session.controller.events
        )
        await session.close()

    asyncio.run(scenario())


def test_provider_and_sink_failures_keep_distinct_classification() -> None:
    class BrokenLlm(FakeLLM):
        async def stream(self, transcript: str):
            if transcript:
                raise ValueError("provider broke")
            yield ""

    async def scenario() -> None:
        async def failed_sink(_: SessionEvent) -> None:
            raise LookupError("sink broke")

        session = AgentSession.from_config(
            AgentSessionConfig("two-failures"),
            AgentProviders(llm=BrokenLlm([])),
            emit=failed_sink,
        )
        turn_id = await session.start_turn("hello")
        with pytest.raises(RuntimeError, match="provider broke"):
            await session.wait_turn(turn_id)
        await session.wait_event_sink_idle()

        failed_round = session.controller.get_round("two-failures:turn-1")
        assert failed_round is not None and failed_round.state is RoundState.FAILED
        assert session.controller.events[-1].data["stage"] == ProviderStage.LLM.value
        assert any(
            failure.event_type == "SessionErrorEvent"
            and failure.error_type == "LookupError"
            for failure in session.event_sink_failures
        )
        await session.close()

    asyncio.run(scenario())


def test_sink_privacy_defaults_and_explicit_browser_style_opt_in() -> None:
    class BrokenLlm(FakeLLM):
        async def stream(self, transcript: str):
            if transcript:
                raise RuntimeError("secret provider detail")
            yield ""

    async def collect(config: AgentSessionConfig) -> list[SessionEvent]:
        events: list[SessionEvent] = []

        async def sink(event: SessionEvent) -> None:
            events.append(event)

        audio = []

        async def emit_audio(frame) -> None:
            audio.append(frame)

        session = AgentSession.from_config(
            config,
            AgentProviders(llm=FakeLLM(["spoken."]), tts=FakeTTS()),
            emit=sink,
            emit_audio=emit_audio,
        )
        turn_id = await session.start_turn("private transcript")
        assert await session.wait_turn(turn_id) == "spoken."
        await session.acknowledge_played(turn_id, audio[0].frame_id)
        await session.wait_event_sink_idle()
        assert all(not hasattr(event, "transcript") for event in events)
        await session.close()
        return events

    async def scenario() -> None:
        default_events = await collect(AgentSessionConfig("privacy-default"))
        assert [
            event.played_text
            for event in default_events
            if isinstance(event, PlaybackStateEvent) and event.played_frames
        ] == [""]

        opted_in = await collect(
            AgentSessionConfig(
                "privacy-opt-in",
                event_privacy=SessionEventPrivacy(include_played_text=True),
            )
        )
        assert [
            event.played_text
            for event in opted_in
            if isinstance(event, PlaybackStateEvent) and event.played_frames
        ] == ["spoken."]

        errors: list[SessionEvent] = []

        async def error_sink(event: SessionEvent) -> None:
            errors.append(event)

        failed = AgentSession.from_config(
            AgentSessionConfig("private-error"),
            AgentProviders(llm=BrokenLlm([])),
            emit=error_sink,
        )
        turn_id = await failed.start_turn("private transcript")
        with pytest.raises(RuntimeError, match="secret provider detail"):
            await failed.wait_turn(turn_id)
        await failed.wait_event_sink_idle()
        provider_errors = [event for event in errors if isinstance(event, SessionErrorEvent)]
        assert len(provider_errors) == 1
        assert provider_errors[0].stage is ProviderStage.LLM
        assert provider_errors[0].message == "provider operation failed"
        assert failed.event_sink_failures == ()
        await failed.close()

        raw_errors: list[SessionEvent] = []

        async def raw_error_sink(event: SessionEvent) -> None:
            raw_errors.append(event)

        opted_error = AgentSession.from_config(
            AgentSessionConfig(
                "raw-error",
                event_privacy=SessionEventPrivacy(
                    include_provider_error_message=True
                ),
            ),
            AgentProviders(llm=BrokenLlm([])),
            emit=raw_error_sink,
        )
        raw_turn = await opted_error.start_turn("private transcript")
        with pytest.raises(RuntimeError, match="secret provider detail"):
            await opted_error.wait_turn(raw_turn)
        await opted_error.wait_event_sink_idle()
        assert any(
            isinstance(event, SessionErrorEvent)
            and event.message == "secret provider detail"
            for event in raw_errors
        )
        await opted_error.close()

    asyncio.run(scenario())


def test_policy_rejection_is_a_typed_event_and_keeps_the_active_turn() -> None:
    release = asyncio.Event()

    class BlockingLlm(FakeLLM):
        async def stream(self, transcript: str):
            yield transcript
            await release.wait()

    async def scenario() -> None:
        events: list[SessionEvent] = []

        async def emit(event: SessionEvent) -> None:
            events.append(event)

        session = AgentSession.from_config(
            AgentSessionConfig(
                "policy-session",
                TurnPolicy(
                    allow_speech_interruptions=False,
                    allow_turn_replacement=False,
                ),
            ),
            AgentProviders(llm=BlockingLlm([])),
            emit=emit,
        )
        first = await session.start_turn("first")
        rejected = await session.start_utterance()
        with pytest.raises(RuntimeError, match="replacement is disabled"):
            await session.start_turn("second")
        await session.wait_event_sink_idle()

        policy_events = [event for event in events if isinstance(event, TurnPolicyRejectedEvent)]
        assert rejected.blocked_by_policy is True
        assert session.active_turn_id == first
        assert [event.action for event in policy_events] == [
            TurnPolicyAction.SPEECH_INTERRUPTION,
            TurnPolicyAction.TURN_REPLACEMENT,
        ]
        assert all(event.turn_id == first for event in policy_events)
        assert all(event.round_id == "policy-session:turn-1" for event in policy_events)

        release.set()
        assert await session.wait_turn(first) == "first"

    asyncio.run(scenario())


def test_event_sink_failure_cannot_leave_an_interrupted_provider_task_running() -> None:
    cancelled = False

    class BlockingLlm(FakeLLM):
        async def stream(self, transcript: str):
            nonlocal cancelled
            try:
                yield transcript
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                cancelled = True
                raise

    async def scenario() -> None:
        async def emit(event: SessionEvent) -> None:
            if isinstance(event, TurnCancelledEvent):
                raise RuntimeError("event sink closed")

        session = AgentSession.from_config(
            AgentSessionConfig("sink-failure"),
            AgentProviders(llm=BlockingLlm([])),
            emit=emit,
        )
        turn_id = await session.start_turn("hello")
        await asyncio.sleep(0)

        await session.interrupt(reason="barge_in")
        await session.wait_event_sink_idle()

        assert cancelled is True
        assert session.active_turn_id is None
        snapshot = session.controller.get_round(f"sink-failure:turn-{turn_id}")
        assert snapshot is not None
        assert snapshot.state is RoundState.INTERRUPTED
        assert any(
            failure.event_type == "TurnCancelledEvent"
            and failure.error_type == "RuntimeError"
            for failure in session.event_sink_failures
        )

    asyncio.run(scenario())
