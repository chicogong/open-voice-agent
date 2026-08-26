import asyncio
from dataclasses import FrozenInstanceError

import pytest

from open_voice_agent.runtime import (
    AgentProviders,
    AgentSession,
    AgentSessionConfig,
    AssistantTextEvent,
    SessionEvent,
    TurnPolicy,
)
from open_voice_agent.testing import FakeLLM, FakeTTS


def test_session_config_is_immutable_and_validates_public_invariants() -> None:
    config = AgentSessionConfig(
        session_id="voice-1",
        turn_policy=TurnPolicy(tts_sentence_max_chars=24),
    )

    assert config.session_id == "voice-1"
    assert config.turn_policy.tts_sentence_max_chars == 24
    with pytest.raises(FrozenInstanceError):
        config.session_id = "other"  # type: ignore[misc]
    with pytest.raises(ValueError, match="session_id"):
        AgentSessionConfig(session_id="  ")
    with pytest.raises(ValueError, match="must not be negative"):
        AgentSessionConfig(session_id="valid", conversation_history_turns=-1)
    with pytest.raises(ValueError, match="tts_sentence_max_chars"):
        TurnPolicy(tts_sentence_max_chars=0)
    with pytest.raises(ValueError, match="tts requires"):
        AgentProviders(tts=FakeTTS())


def test_session_from_config_applies_typed_providers_and_tts_policy() -> None:
    async def scenario() -> None:
        messages: list[SessionEvent] = []
        audio = []

        async def emit(message: SessionEvent) -> None:
            messages.append(message)

        async def emit_audio(frame) -> None:
            audio.append(frame)

        session = AgentSession.from_config(
            AgentSessionConfig(
                session_id="configured",
                turn_policy=TurnPolicy(tts_sentence_max_chars=5),
            ),
            AgentProviders(
                llm=FakeLLM(["abcdefghij"]),
                tts=FakeTTS(duration_ms=20),
            ),
            emit=emit,
            emit_audio=emit_audio,
        )
        await session.warmup()

        turn_id = await session.start_turn("hello")
        assert await session.wait_turn(turn_id) == "abcdefghij"
        assert [frame.text for frame in audio] == ["abcde", "fghij"]
        assert session.turn_policy.tts_sentence_max_chars == 5
        assert any(isinstance(message, AssistantTextEvent) and message.is_final for message in messages)

    asyncio.run(scenario())


def test_turn_policy_can_reject_speech_interruption_without_cancelling_output() -> None:
    release = asyncio.Event()

    class BlockingLlm(FakeLLM):
        async def stream(self, transcript: str):
            yield transcript
            await release.wait()

    async def scenario() -> None:
        async def emit(_: dict[str, object]) -> None:
            pass

        session = AgentSession.from_config(
            AgentSessionConfig(
                session_id="uninterruptible",
                turn_policy=TurnPolicy(allow_speech_interruptions=False),
            ),
            AgentProviders(llm=BlockingLlm([])),
            emit=emit,
        )
        await session.warmup()
        turn_id = await session.start_turn("first")

        rejected = await session.start_utterance(reason="user_speech")
        assert rejected.turn_id is None
        assert rejected.interrupted_turn_id is None
        assert rejected.blocked_by_policy is True
        assert session.active_turn_id == turn_id

        release.set()
        assert await session.wait_turn(turn_id) == "first"

    asyncio.run(scenario())


def test_turn_policy_can_reject_programmatic_turn_replacement() -> None:
    release = asyncio.Event()

    class BlockingLlm(FakeLLM):
        async def stream(self, transcript: str):
            yield transcript
            await release.wait()

    async def scenario() -> None:
        async def emit(_: dict[str, object]) -> None:
            pass

        session = AgentSession.from_config(
            AgentSessionConfig(
                session_id="single-turn",
                turn_policy=TurnPolicy(allow_turn_replacement=False),
            ),
            AgentProviders(llm=BlockingLlm([])),
            emit=emit,
        )
        await session.warmup()
        first = await session.start_turn("first")

        with pytest.raises(RuntimeError, match="replacement is disabled"):
            await session.start_turn("second")
        assert session.active_turn_id == first

        release.set()
        assert await session.wait_turn(first) == "first"

    asyncio.run(scenario())
