"""High-level VoiceAgent facade for 10-line local or cloud voice setups."""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from open_voice_agent.knowledge import KnowledgeRetriever
from open_voice_agent.llm.ollama import DEFAULT_SYSTEM_PROMPT, OllamaStreamingLlm
from open_voice_agent.llm.openai_compat import OpenAICompatibleLlm
from open_voice_agent.memory import MemoryStore
from open_voice_agent.runtime.agent_session import AgentSession
from open_voice_agent.runtime.audio import AudioFrame
from open_voice_agent.runtime.config import AgentProviders, AgentSessionConfig, TurnPolicy
from open_voice_agent.runtime.events import SessionEvent, TurnCancelledEvent, TurnLatencyEvent
from open_voice_agent.runtime.providers import (
    ConversationTurn,
    LLMProvider,
    StreamingInputTTSProvider,
    ToolDefinition,
    TTSProvider,
)
from open_voice_agent.runtime.turn_bridge import (
    LocalRuleTurnEngine,
    TurnDecisionEngine,
    TurnDirective,
)

if TYPE_CHECKING:
    from open_voice_agent.asr.model import AsyncStreamingAsrProvider, StreamingAsrProvider

EventCallback = Callable[[SessionEvent], Awaitable[None]]
AudioCallback = Callable[[AudioFrame], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class AgentTurnReply:
    """Structured result of one completed or cancelled VoiceAgent turn."""

    turn_id: int
    user_text: str
    assistant_text: str
    audio_frames: tuple[AudioFrame, ...]
    latency_durations_ms: Mapping[str, float]
    cancelled: bool = False


class VoiceAgent:
    """Ergonomic facade wrapping ``AgentSession``, providers, and Smart Turn."""

    def __init__(
        self,
        *,
        llm: LLMProvider,
        asr: StreamingAsrProvider | AsyncStreamingAsrProvider | None = None,
        tts: TTSProvider | StreamingInputTTSProvider | None = None,
        session_id: str = "voice-agent",
        turn_policy: TurnPolicy | None = None,
        smart_turn: bool = True,
        turn_engine: TurnDecisionEngine | None = None,
        own_providers: bool = False,
        conversation_history_turns: int = 6,
        tools: Sequence[ToolDefinition] = (),
        knowledge: KnowledgeRetriever | None = None,
        memory: MemoryStore | None = None,
        on_event: EventCallback | None = None,
        on_audio: AudioCallback | None = None,
    ) -> None:
        self._asr = asr
        self._llm = llm
        self._tts = tts
        self.knowledge = knowledge
        self.memory = memory
        self._smart_turn = smart_turn
        self._turn_engine = turn_engine or (LocalRuleTurnEngine() if smart_turn else None)
        self._on_event = on_event
        self._on_audio = on_audio
        self._is_mock = False
        self._turn_audio: dict[str, list[AudioFrame]] = {}
        self._turn_latency: dict[int, dict[str, float]] = {}
        self._cancelled_turns: set[int] = set()

        async def _handle_event(event: SessionEvent) -> None:
            if isinstance(event, TurnLatencyEvent):
                self._turn_latency[event.turn_id] = dict(event.durations_ms)
            elif isinstance(event, TurnCancelledEvent):
                self._cancelled_turns.add(event.turn_id)
            if self._on_event is not None:
                await self._on_event(event)

        async def _handle_audio(frame: AudioFrame) -> None:
            self._turn_audio.setdefault(frame.round_id, []).append(frame)
            if self._on_audio is not None:
                await self._on_audio(frame)

        self.session = AgentSession.from_config(
            AgentSessionConfig(
                session_id=session_id,
                own_providers=own_providers,
                turn_policy=turn_policy or TurnPolicy(),
                conversation_history_turns=conversation_history_turns,
            ),
            AgentProviders(asr=asr, llm=llm, tts=tts),
            emit=_handle_event,
            emit_audio=_handle_audio if tts is not None else None,
            turn_engine=self._turn_engine,
            tools=tools,
            knowledge=knowledge,
            memory=memory,
        )

    @classmethod
    def mock(
        cls,
        *,
        session_id: str = "voice-agent-mock",
        smart_turn: bool = True,
        tools: Sequence[ToolDefinition] = (),
        knowledge: KnowledgeRetriever | None = None,
        memory: MemoryStore | None = None,
        on_event: EventCallback | None = None,
        on_audio: AudioCallback | None = None,
    ) -> VoiceAgent:
        """Create a zero-download deterministic agent for instant local testing."""
        from open_voice_agent.asr.model import StreamingAsrFactoryAdapter
        from open_voice_agent.demo import DemoLlmProvider, DemoStreamingAsr, DemoTtsProvider

        agent = cls(
            asr=StreamingAsrFactoryAdapter(DemoStreamingAsr),
            llm=DemoLlmProvider(),
            tts=DemoTtsProvider(),
            session_id=session_id,
            smart_turn=smart_turn,
            own_providers=True,
            tools=tools,
            knowledge=knowledge,
            memory=memory,
            on_event=on_event,
            on_audio=on_audio,
        )
        agent._is_mock = True
        return agent

    @classmethod
    def from_env(
        cls,
        *,
        session_id: str = "voice-agent",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        asr: StreamingAsrProvider | AsyncStreamingAsrProvider | None = None,
        tts: TTSProvider | StreamingInputTTSProvider | None = None,
        smart_turn: bool = True,
        tools: Sequence[ToolDefinition] = (),
        knowledge: KnowledgeRetriever | None = None,
        memory: MemoryStore | None = None,
        on_event: EventCallback | None = None,
        on_audio: AudioCallback | None = None,
    ) -> VoiceAgent:
        """Auto-configure an LLM from environment variables (OpenAI-compatible or local Ollama)."""
        llm: LLMProvider
        if os.environ.get("OVA_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY"):
            llm = OpenAICompatibleLlm.from_env(system_prompt=system_prompt)
        else:
            llm = OllamaStreamingLlm(
                base_url=os.environ.get("OVA_OLLAMA_URL", "http://127.0.0.1:11434"),
                model=os.environ.get("OVA_LLM_MODEL", "qwen3:4b-instruct"),
                system_prompt=system_prompt,
            )
        return cls(
            asr=asr,
            llm=llm,
            tts=tts,
            session_id=session_id,
            smart_turn=smart_turn,
            own_providers=True,
            tools=tools,
            knowledge=knowledge,
            memory=memory,
            on_event=on_event,
            on_audio=on_audio,
        )

    @property
    def history(self) -> tuple[ConversationTurn, ...]:
        """Confirmed conversation turns including playout-reconciled interrupted turns."""
        return self.session.conversation_history

    async def __aenter__(self) -> VoiceAgent:
        await self.session.warmup()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def close(self) -> None:
        await self.session.close()

    async def ask(self, text: str, *, auto_ack_playback: bool = True) -> AgentTurnReply:
        """Run one text-to-response (and optional TTS) turn and return the structured reply."""
        turn_id = await self.session.start_turn(text)
        round_id = self.session.round_id_for_turn(turn_id)
        assistant_text = await self.session.wait_turn(turn_id)
        await self.session.wait_event_sink_idle()
        frames = tuple(self._turn_audio.pop(round_id, ()))
        if auto_ack_playback and frames:
            for frame in frames:
                await self.session.acknowledge_played(turn_id, frame.frame_id)
            await self.session.wait_event_sink_idle()
        return AgentTurnReply(
            turn_id=turn_id,
            user_text=text.strip(),
            assistant_text=assistant_text,
            audio_frames=frames,
            latency_durations_ms=dict(self._turn_latency.get(turn_id, {})),
            cancelled=turn_id in self._cancelled_turns,
        )

    async def evaluate_turn(
        self,
        *,
        now_ms: int,
        speech_active: bool,
        echo_likely: bool = False,
        transcript: str | None = None,
        is_final: bool = False,
        semantic_complete: float | None = None,
        semantic_backchannel: float = 0.0,
        tool_running: bool = False,
    ) -> TurnDirective:
        """Delegate live turn/barge-in gating to the configured TurnDecisionEngine."""
        return await self.session.evaluate_turn(
            now_ms=now_ms,
            speech_active=speech_active,
            echo_likely=echo_likely,
            transcript=transcript,
            is_final=is_final,
            semantic_complete=semantic_complete,
            semantic_backchannel=semantic_backchannel,
            tool_running=tool_running,
        )

    async def interrupt(self, *, reason: str = "user_speech") -> int | None:
        return await self.session.interrupt(reason=reason)

    def serve_browser(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        model_factory: Any = None,
    ) -> None:
        """Serve the local browser diagnostics UI backed by this agent's providers."""
        try:
            from aiohttp import web
        except ImportError as error:
            raise RuntimeError("install the 'browser' extra to run the browser UI") from error
        from open_voice_agent.transport.browser import create_browser_app

        resolved_model_factory = model_factory
        if resolved_model_factory is None and self._is_mock:
            from open_voice_agent.demo import DemoEnergyVad

            resolved_model_factory = DemoEnergyVad
        app = create_browser_app(
            model_factory=resolved_model_factory,
            asr_provider=self._asr,
            llm_provider=self._llm,
            tts_provider=self._tts,
            turn_engine_factory=LocalRuleTurnEngine if self._smart_turn else None,
            own_providers=False,
            demo_mode=self._is_mock,
        )
        web.run_app(app, host=host, port=port, print=None)
