"""Minimal third-party streaming LLM adapter using only documented imports."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from open_voice_agent.runtime import (
    AgentProviders,
    AgentSession,
    AgentSessionConfig,
    CancellationMode,
    ProviderCapabilities,
    ProviderStage,
    SessionEvent,
    TurnPolicy,
)


class EchoLlm:
    capabilities = ProviderCapabilities(
        stage=ProviderStage.LLM,
        streaming_input=False,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
    )

    async def stream(self, transcript: str) -> AsyncIterator[str]:
        yield "You said: "
        yield transcript


async def run_example() -> tuple[str, list[SessionEvent]]:
    events: list[SessionEvent] = []

    async def emit(event: SessionEvent) -> None:
        events.append(event)

    session = AgentSession.from_config(
        AgentSessionConfig(
            session_id="custom-llm-example",
            turn_policy=TurnPolicy(allow_turn_replacement=False),
        ),
        AgentProviders(llm=EchoLlm()),
        emit=emit,
    )
    await session.warmup()
    turn_id = await session.start_turn("hello")
    response = await session.wait_turn(turn_id)
    await session.close()
    return response, events


if __name__ == "__main__":
    text, _ = asyncio.run(run_example())
    print(text)
