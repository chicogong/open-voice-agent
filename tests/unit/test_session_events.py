import asyncio

import pytest

from open_voice_agent.runtime import (
    AgentProviders,
    AgentSession,
    AgentSessionConfig,
    AssistantTextEvent,
    RoundState,
    SessionEvent,
    SessionLifecycleEvent,
    SessionLifecycleState,
    TurnCancelledEvent,
    TurnPolicy,
    TurnPolicyAction,
    TurnPolicyRejectedEvent,
    TurnStateEvent,
)
from open_voice_agent.testing import FakeLLM


def test_session_event_bus_reports_lifecycle_turn_and_cancellation_in_order() -> None:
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

        with pytest.raises(RuntimeError, match="event sink closed"):
            await session.interrupt(reason="barge_in")

        assert cancelled is True
        assert session.active_turn_id is None
        snapshot = session.controller.get_round(f"sink-failure:turn-{turn_id}")
        assert snapshot is not None
        assert snapshot.state is RoundState.INTERRUPTED

    asyncio.run(scenario())
