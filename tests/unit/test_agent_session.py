import asyncio

import pytest

from open_voice_agent.runtime import (
    AgentSession,
    CancellationMode,
    ProviderBinding,
    ProviderCapabilities,
    ProviderLifecycleManager,
    ProviderLifecycleState,
    ProviderStage,
    RoundEventType,
    RoundState,
)
from open_voice_agent.testing import FakeLLM, FakeTTS


async def wait_until_idle(session: AgentSession) -> None:
    for _ in range(100):
        if session.active_turn_id is None:
            return
        await asyncio.sleep(0)
    raise AssertionError("session did not become idle")


def test_agent_session_owns_round_state_streaming_and_playback() -> None:
    async def scenario() -> None:
        messages: list[dict[str, object]] = []
        audio = []

        async def emit(message: dict[str, object]) -> None:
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
        assert played.played_text == "第一句。第二句。"
        assert any(message.get("played_frames") == 2 for message in messages)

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
        messages: list[dict[str, object]] = []

        async def emit(message: dict[str, object]) -> None:
            messages.append(message)

        session = AgentSession(
            "session-stale", llm=CancellationIgnoringLlm(), emit=emit
        )
        await session.warmup()
        await session.start_turn("accepted")
        while not any(message.get("delta") == "accepted" for message in messages):
            await asyncio.sleep(0)

        await session.interrupt(reason="barge_in")

        assert not any(message.get("delta") == "stale" for message in messages)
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
        messages: list[dict[str, object]] = []

        async def emit(message: dict[str, object]) -> None:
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
        assert messages[-1] == {"type": "error", "stage": "tts", "message": "tts offline"}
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
        messages: list[dict[str, object]] = []

        async def emit(message: dict[str, object]) -> None:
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

        snapshot = session.controller.get_round("session-supervision:turn-1")
        assert snapshot is not None
        assert snapshot.state is RoundState.FAILED
        assert provider.cancelled is True
        assert session.active_turn_id is None
        assert messages[-1]["stage"] == "tts"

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
        lifecycle = ProviderLifecycleManager(
            (ProviderBinding(ProviderStage.LLM, provider),)
        )

        async def emit(_: dict[str, object]) -> None:
            pass

        first = AgentSession(
            "first", llm=provider, emit=emit, provider_lifecycle=lifecycle
        )
        second = AgentSession(
            "second", llm=provider, emit=emit, provider_lifecycle=lifecycle
        )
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

        session = AgentSession(
            "owned", llm=provider, emit=emit, own_providers=True
        )
        with pytest.raises(RuntimeError, match="requires warmup"):
            await session.start_turn("too early")

        await session.warmup()
        await session.close()
        await session.close()

        assert provider.events == ["warmup", "close"]
        with pytest.raises(RuntimeError, match="closed"):
            await session.start_turn("too late")

    asyncio.run(scenario())
