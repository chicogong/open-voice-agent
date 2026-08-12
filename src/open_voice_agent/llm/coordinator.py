"""Compatibility import for the transport-neutral streaming session."""

from __future__ import annotations

from collections.abc import Mapping

from open_voice_agent.runtime.agent_session import AgentSession, AudioEmitter, SessionEventSink
from open_voice_agent.runtime.config import SessionEventPrivacy
from open_voice_agent.runtime.latency import TurnLatencyTracker
from open_voice_agent.runtime.providers import LLMProvider, TTSProvider


class StreamingTurnCoordinator(AgentSession):
    """Deprecated compatibility wrapper; use `runtime.AgentSession`."""

    def __init__(
        self,
        provider: LLMProvider,
        emit: SessionEventSink,
        *,
        tts_provider: TTSProvider | None = None,
        emit_audio: AudioEmitter | None = None,
        latency: TurnLatencyTracker | None = None,
    ) -> None:
        super().__init__(
            "browser",
            llm=provider,
            emit=emit,
            tts=tts_provider,
            emit_audio=emit_audio,
            latency=latency,
            round_id_factory=lambda turn_id: f"browser-turn-{turn_id}",
            # Preserve the deprecated wrapper's existing callback payloads.
            event_privacy=SessionEventPrivacy(
                include_played_text=True,
                include_provider_error_message=True,
            ),
        )

    async def start(
        self,
        transcript: str,
        *,
        initial_milestones: Mapping[str, int] | None = None,
    ) -> int:
        await self.warmup()
        return await self.start_turn(transcript, initial_milestones=initial_milestones)
