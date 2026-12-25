"""Transport-neutral streaming response session with one active turn."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from open_voice_agent.asr.model import (
    AsyncStreamingAsr,
    AsyncStreamingAsrProvider,
    StreamingAsr,
    StreamingAsrProvider,
    TranscriptUpdate,
)
from open_voice_agent.runtime.audio import AudioFrame
from open_voice_agent.runtime.backchannel import BackchannelController, BackchannelCue
from open_voice_agent.runtime.config import (
    AgentProviders,
    AgentSessionConfig,
    SessionEventPrivacy,
    TurnPolicy,
)
from open_voice_agent.runtime.events import (
    AssistantTextEvent,
    PlaybackStateEvent,
    RoundState,
    SessionErrorEvent,
    SessionEvent,
    SessionLifecycleEvent,
    SessionLifecycleState,
    ToolCallEvent,
    ToolResultEvent,
    TurnCancelledEvent,
    TurnDecisionEvent,
    TurnPolicyAction,
    TurnPolicyRejectedEvent,
    TurnStateEvent,
)
from open_voice_agent.runtime.latency import TurnLatencyTracker
from open_voice_agent.runtime.playback import PlaybackLedger, PlaybackSnapshot
from open_voice_agent.runtime.provider_lifecycle import (
    ProviderBinding,
    ProviderLifecycleManager,
)
from open_voice_agent.runtime.providers import (
    ConversationalLLMProvider,
    ConversationTurn,
    LLMProvider,
    ProviderStage,
    StreamingInputTTSProvider,
    StreamingTtsStream,
    ToolCall,
    ToolCallingLLMProvider,
    ToolDefinition,
    ToolExchange,
    ToolResult,
    TTSProvider,
)
from open_voice_agent.runtime.round_controller import RoundController
from open_voice_agent.runtime.turn_bridge import (
    LocalRuleTurnEngine,
    TurnAction,
    TurnDecisionEngine,
    TurnDirective,
)
from open_voice_agent.tts.sentences import SentenceBuffer
from open_voice_agent.vad.frame import PcmFrame

if TYPE_CHECKING:
    from open_voice_agent.knowledge import KnowledgeChunk, KnowledgeRetriever
    from open_voice_agent.memory import MemoryFact, MemoryStore

SessionEventSink = Callable[[SessionEvent], Awaitable[None]]
AudioEmitter = Callable[[AudioFrame], Awaitable[None]]
RoundIdFactory = Callable[[int], str]


@dataclass(frozen=True, slots=True)
class SessionTranscript:
    utterance_id: int
    text: str
    is_final: bool


@dataclass(frozen=True, slots=True)
class UtteranceStartResult:
    utterance_id: int | None
    turn_id: int | None
    interrupted_turn_id: int | None
    transcripts: tuple[SessionTranscript, ...]
    blocked_by_policy: bool = False


class SessionProviderError(RuntimeError):
    """A synchronous session-provider operation failed at a known stage."""

    def __init__(self, stage: ProviderStage, error: Exception) -> None:
        self.stage = stage
        self.error = error
        super().__init__(str(error))


class _ProviderExecutionError(RuntimeError):
    def __init__(self, stage: ProviderStage, error: Exception) -> None:
        self.stage = stage
        self.error = error
        super().__init__(str(error))


@dataclass(frozen=True, slots=True)
class SessionEventSinkFailure:
    """A sink callback failure isolated from provider execution."""

    sequence: int
    event_type: str
    error_type: str


class _SessionEventDelivery:
    """FIFO delivery to exactly one sink without blocking event producers."""

    def __init__(self, sink: SessionEventSink, privacy: SessionEventPrivacy) -> None:
        self._sink = sink
        self._privacy = privacy
        self._queue: asyncio.Queue[SessionEvent | None] = asyncio.Queue()
        self._worker: asyncio.Task[None] | None = None
        self._next_sequence = 1
        self._failures: list[SessionEventSinkFailure] = []
        self._closing = False

    @property
    def failures(self) -> tuple[SessionEventSinkFailure, ...]:
        return tuple(self._failures)

    async def publish(self, event: SessionEvent) -> None:
        if self._closing:
            return
        delivered = replace(self._redact(event), sequence=self._next_sequence)
        self._next_sequence += 1
        self._queue.put_nowait(delivered)
        if self._worker is None:
            self._worker = asyncio.create_task(self._consume(), name=f"session-event-sink:{event.session_id}")

    async def wait_idle(self) -> None:
        await self._queue.join()

    async def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        if self._worker is None:
            return
        self._queue.put_nowait(None)
        await self._worker

    async def _consume(self) -> None:
        while True:
            event = await self._queue.get()
            try:
                if event is None:
                    return
                try:
                    await self._sink(event)
                except Exception as error:
                    self._failures.append(
                        SessionEventSinkFailure(
                            sequence=event.sequence,
                            event_type=type(event).__name__,
                            error_type=type(error).__name__,
                        )
                    )
            finally:
                self._queue.task_done()

    def _redact(self, event: SessionEvent) -> SessionEvent:
        if isinstance(event, PlaybackStateEvent) and not self._privacy.include_played_text:
            return replace(event, played_text="")
        if isinstance(event, SessionErrorEvent) and not self._privacy.include_provider_error_message:
            return replace(event, message="provider operation failed")
        return event


class AgentSession:
    """Own streaming LLM/TTS turns independently from any transport."""

    def __init__(
        self,
        session_id: str,
        *,
        llm: LLMProvider | None,
        emit: SessionEventSink,
        asr: StreamingAsrProvider | AsyncStreamingAsrProvider | None = None,
        tts: TTSProvider | StreamingInputTTSProvider | None = None,
        emit_audio: AudioEmitter | None = None,
        own_providers: bool = False,
        provider_lifecycle: ProviderLifecycleManager | None = None,
        close_provider_lifecycle: bool | None = None,
        latency: TurnLatencyTracker | None = None,
        round_id_factory: RoundIdFactory | None = None,
        turn_policy: TurnPolicy | None = None,
        turn_engine: TurnDecisionEngine | None = None,
        event_privacy: SessionEventPrivacy | None = None,
        conversation_history_turns: int = 6,
        tools: Sequence[ToolDefinition] = (),
        knowledge: KnowledgeRetriever | None = None,
        memory: MemoryStore | None = None,
        backchannel: BackchannelController | None = None,
        on_backchannel: Callable[[BackchannelCue], Awaitable[None] | None] | None = None,
        on_backchannel_cancel: Callable[[BackchannelCue], Awaitable[None] | None] | None = None,
    ) -> None:
        if (tts is None) != (emit_audio is None):
            raise ValueError("tts and emit_audio must be configured together")
        if tts is not None and llm is None:
            raise ValueError("tts requires an llm provider")
        if provider_lifecycle is not None and own_providers:
            raise ValueError("own_providers cannot be combined with a shared provider_lifecycle")
        if conversation_history_turns < 0:
            raise ValueError("conversation_history_turns must not be negative")
        tool_tuple = tuple(tools)
        tool_map: dict[str, ToolDefinition] = {}
        for tool in tool_tuple:
            if tool.name in tool_map:
                raise ValueError(f"duplicate tool name: {tool.name}")
            tool_map[tool.name] = tool

        self.session_id = session_id
        self.controller = RoundController(session_id)
        self.playback = PlaybackLedger()
        self._asr = asr
        self._llm = llm
        self._tools = tool_tuple
        self._tool_map = tool_map
        self._knowledge = knowledge
        self._memory = memory
        self._background_tasks: set[asyncio.Task[None]] = set()
        self._event_delivery = _SessionEventDelivery(emit, event_privacy or SessionEventPrivacy())
        self._emit = self._event_delivery.publish
        self._tts = tts
        self._emit_audio = emit_audio
        self._latency = latency or TurnLatencyTracker()
        self.turn_policy = turn_policy or TurnPolicy()
        self._turn_engine = turn_engine
        self._turn_engine_round_id: str | None = None
        self._round_id_factory = round_id_factory or (lambda turn_id: f"{session_id}:turn-{turn_id}")
        if provider_lifecycle is None:
            bindings = []
            if asr is not None:
                bindings.append(ProviderBinding(ProviderStage.ASR, asr, owned=own_providers))
            if llm is not None:
                bindings.append(ProviderBinding(ProviderStage.LLM, llm, owned=own_providers))
            if tts is not None:
                bindings.append(ProviderBinding(ProviderStage.TTS, tts, owned=own_providers))
            self.provider_lifecycle = ProviderLifecycleManager(tuple(bindings))
            self._close_provider_lifecycle = True if close_provider_lifecycle is None else close_provider_lifecycle
        else:
            self.provider_lifecycle = provider_lifecycle
            self._close_provider_lifecycle = False if close_provider_lifecycle is None else close_provider_lifecycle

        self._next_turn_id = 1
        self._utterance_id = 0
        self._active_asr: StreamingAsr | None = None
        self._active_async_asr: AsyncStreamingAsr | None = None
        self._active_tts_stream: StreamingTtsStream | None = None
        self._active_tool_task: asyncio.Task[str] | None = None
        self._tool_running = False
        self._pending_utterance_turn_id: int | None = None
        self._round_ids: dict[int, str] = {}
        self._turn_tasks: dict[int, asyncio.Task[None]] = {}
        self._turn_transcripts: dict[int, str] = {}
        self._response_text: dict[int, str] = {}
        self._conversation_history: list[ConversationTurn] = []
        self._conversation_history_turns = conversation_history_turns
        self._generation = 0
        self._active_turn_id: int | None = None
        self._active_turn_interruptible = True
        self._backchannel = backchannel
        self._on_backchannel = on_backchannel
        self._on_backchannel_cancel = on_backchannel_cancel
        self._queued_transcripts: deque[tuple[str, Mapping[str, int] | None]] = deque(maxlen=16)
        self._task: asyncio.Task[None] | None = None
        self._closed = False
        self._ready_emitted = False

    @classmethod
    def from_config(
        cls,
        config: AgentSessionConfig,
        providers: AgentProviders,
        *,
        emit: SessionEventSink,
        emit_audio: AudioEmitter | None = None,
        provider_lifecycle: ProviderLifecycleManager | None = None,
        close_provider_lifecycle: bool | None = None,
        latency: TurnLatencyTracker | None = None,
        round_id_factory: RoundIdFactory | None = None,
        turn_engine: TurnDecisionEngine | None = None,
        tools: Sequence[ToolDefinition] = (),
        knowledge: KnowledgeRetriever | None = None,
        memory: MemoryStore | None = None,
    ) -> AgentSession:
        """Construct a session without transport-specific provider arguments."""
        return cls(
            config.session_id,
            asr=providers.asr,
            llm=providers.llm,
            emit=emit,
            tts=providers.tts,
            emit_audio=emit_audio,
            own_providers=config.own_providers,
            provider_lifecycle=provider_lifecycle,
            close_provider_lifecycle=close_provider_lifecycle,
            latency=latency,
            round_id_factory=round_id_factory,
            turn_policy=config.turn_policy,
            turn_engine=turn_engine,
            event_privacy=config.event_privacy,
            conversation_history_turns=config.conversation_history_turns,
            tools=tools,
            knowledge=knowledge,
            memory=memory,
        )

    @property
    def active_turn_id(self) -> int | None:
        if self._task is None or self._task.done():
            return self._pending_utterance_turn_id
        return self._active_turn_id

    @property
    def is_assistant_speaking(self) -> bool:
        active = self.controller.active_round
        return active is not None and active.state is RoundState.SPEAKING

    @property
    def is_tool_running(self) -> bool:
        return self._tool_running

    @property
    def tools(self) -> tuple[ToolDefinition, ...]:
        return self._tools

    @property
    def conversation_history(self) -> tuple[ConversationTurn, ...]:
        """Confirmed conversation turns (including playout-reconciled interrupted turns)."""
        return tuple(self._conversation_history)

    def clear_history(self) -> None:
        """Reset multi-turn conversation history (e.g., after switching voice persona)."""
        self._conversation_history.clear()

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def event_sink_failures(self) -> tuple[SessionEventSinkFailure, ...]:
        """Failures from the single event sink; never provider failures."""
        return self._event_delivery.failures

    async def wait_event_sink_idle(self) -> None:
        """Wait until the single sink has processed all events already queued."""
        await self._event_delivery.wait_idle()

    def round_id_for_turn(self, turn_id: int) -> str:
        if turn_id not in self._round_ids:
            raise ValueError(f"unknown turn: {turn_id}")
        return self._round_id(turn_id)

    async def warmup(self) -> None:
        if self._closed:
            raise RuntimeError("session is closed")
        await self.provider_lifecycle.warmup()
        await self._emit_ready()

    async def evaluate_turn(
        self,
        *,
        now_ms: int,
        speech_active: bool,
        echo_likely: bool = False,
        transcript: str | None = None,
        is_final: bool = False,
        revision: int | None = None,
        semantic_complete: float | None = None,
        semantic_backchannel: float = 0.0,
        semantic_clarification: float = 0.0,
        input_backlogged: bool = False,
        tool_running: bool = False,
    ) -> TurnDirective:
        """Feed causal observations to the TurnDecisionEngine and enforce safe host actions.

        - ``BACKCHANNEL``, ``IGNORE``, and ``WAIT`` never interrupt active assistant playback.
        - ``INTERRUPT`` cancels the active turn when permitted by ``turn_policy``.
        """
        if self._closed:
            raise RuntimeError("session is closed")
        engine = self._turn_engine
        if engine is None:
            engine = LocalRuleTurnEngine()
            self._turn_engine = engine

        active_turn_id = self.active_turn_id
        active_round_id = (
            self._round_id(active_turn_id) if active_turn_id is not None else f"{self.session_id}:idle"
        )
        if self._turn_engine_round_id != active_round_id:
            engine.begin_turn(self.session_id, active_round_id, now_ms=now_ms)
            self._turn_engine_round_id = active_round_id

        engine.on_assistant_state(
            now_ms,
            speaking=self.is_assistant_speaking,
            tool_running=tool_running or self._tool_running,
        )
        engine.on_vad(now_ms, speech_active=speech_active, echo_likely=echo_likely)
        if transcript is not None:
            engine.on_transcript(now_ms, transcript, is_final=is_final, revision=revision)
        if semantic_complete is not None or semantic_backchannel > 0.0 or semantic_clarification > 0.0:
            engine.on_semantic(
                now_ms,
                complete_probability=0.0 if semantic_complete is None else semantic_complete,
                backchannel_probability=semantic_backchannel,
                clarification_probability=semantic_clarification,
            )

        directive = engine.evaluate(now_ms, input_backlogged=input_backlogged)
        await self._emit(
            TurnDecisionEvent(
                session_id=self.session_id,
                action=directive.action.value,
                reason=directive.reason,
                engine=directive.engine,
                decided_at_ms=directive.decided_at_ms,
                is_current=directive.is_current,
                turn_id=active_turn_id,
                round_id=active_round_id if active_turn_id is not None else None,
            )
        )

        if (
            speech_active
            and directive.action not in (TurnAction.BACKCHANNEL, TurnAction.IGNORE)
            and self._backchannel is not None
        ):
            cancelled_cue = self._backchannel.on_user_speech_continued(now_ms)
            if cancelled_cue is not None and self._on_backchannel_cancel is not None:
                res = self._on_backchannel_cancel(cancelled_cue)
                if inspect.isawaitable(res):
                    await res

        if directive.action is TurnAction.BACKCHANNEL and self._backchannel is not None:
            cue = self._backchannel.maybe_trigger(
                now_ms,
                assistant_speaking=self.is_assistant_speaking,
            )
            if cue is not None and self._on_backchannel is not None:
                res = self._on_backchannel(cue)
                if inspect.isawaitable(res):
                    await res

        if directive.action is TurnAction.INTERRUPT and active_turn_id is not None:
            if not self.turn_policy.allow_speech_interruptions:
                await self._emit(
                    TurnPolicyRejectedEvent(
                        session_id=self.session_id,
                        action=TurnPolicyAction.SPEECH_INTERRUPTION,
                        reason="speech interruptions are disabled by policy",
                        turn_id=active_turn_id,
                        round_id=active_round_id,
                    )
                )
            else:
                await self.interrupt(reason=directive.reason)

        return directive

    @property
    def is_turn_interruptible(self) -> bool:
        return self._active_turn_interruptible

    def set_turn_interruptible(self, interruptible: bool) -> None:
        """Hot-update whether the currently active turn may be interrupted."""
        self._active_turn_interruptible = interruptible

    @property
    def queued_transcripts(self) -> tuple[str, ...]:
        return tuple(item[0] for item in self._queued_transcripts)

    async def start_turn(
        self,
        transcript: str,
        *,
        initial_milestones: Mapping[str, int] | None = None,
        round_id: str | None = None,
        interruptible: bool = True,
        queue_if_protected: bool = False,
    ) -> int:
        if self._closed:
            raise RuntimeError("session is closed")
        self.provider_lifecycle.require_ready()
        await self._emit_ready()
        if self._llm is None:
            raise RuntimeError("session has no llm provider")
        prompt = transcript.strip()
        if not prompt:
            raise ValueError("transcript must not be empty")

        pending_turn_id = self._pending_utterance_turn_id if round_id is None else None
        if pending_turn_id is None:
            if self.active_turn_id is not None and not self._active_turn_interruptible:
                if queue_if_protected:
                    self._queued_transcripts.append((prompt, initial_milestones))
                    return self.active_turn_id
                active_turn_id = self.active_turn_id
                await self._emit(
                    TurnPolicyRejectedEvent(
                        session_id=self.session_id,
                        action=TurnPolicyAction.TURN_REPLACEMENT,
                        reason="active turn is marked non-interruptible",
                        turn_id=active_turn_id,
                        round_id=(self._round_id(active_turn_id) if active_turn_id is not None else None),
                    )
                )
                raise RuntimeError("active turn is marked non-interruptible")
            if self.active_turn_id is not None and not self.turn_policy.allow_turn_replacement:
                active_turn_id = self.active_turn_id
                await self._emit(
                    TurnPolicyRejectedEvent(
                        session_id=self.session_id,
                        action=TurnPolicyAction.TURN_REPLACEMENT,
                        reason="turn replacement is disabled by policy",
                        turn_id=active_turn_id,
                        round_id=(self._round_id(active_turn_id) if active_turn_id is not None else None),
                    )
                )
                raise RuntimeError("turn replacement is disabled by policy")
            await self.interrupt(reason="superseded")
            turn_id = self._next_turn_id
            self._next_turn_id += 1
        else:
            turn_id = pending_turn_id
            self._pending_utterance_turn_id = None
        self._generation += 1
        generation = self._generation
        resolved_round_id = round_id or self._round_ids.get(turn_id, self._round_id_factory(turn_id))
        self._round_ids[turn_id] = resolved_round_id
        self._turn_transcripts[turn_id] = prompt
        self._response_text[turn_id] = ""
        active = self.controller.active_round
        if active is None:
            self.controller.start_round(resolved_round_id)
        elif active.round_id != resolved_round_id:
            raise RuntimeError(f"active round does not match: {active.round_id}")
        self._active_turn_id = turn_id
        self._active_turn_interruptible = interruptible
        try:
            await self._emit_turn_state(turn_id, resolved_round_id, RoundState.CREATED)
            self.controller.transition(
                resolved_round_id,
                RoundState.THINKING,
                data={"transcript": prompt},
            )
            await self._emit_turn_state(turn_id, resolved_round_id, RoundState.THINKING)
            snapshot = self._latency.start(turn_id, initial_milestones)
            await self._emit(snapshot.as_event(session_id=self.session_id, round_id=resolved_round_id))
        except Exception as error:
            self.controller.fail(resolved_round_id, stage="transport", error=str(error))
            self._active_turn_id = None
            self._active_turn_interruptible = True
            raise
        self._task = asyncio.create_task(
            self._run(turn_id, generation, resolved_round_id, prompt),
            name=f"agent-session:{turn_id}",
        )
        self._turn_tasks[turn_id] = self._task

        def discard_completed_task(task: asyncio.Task[None]) -> None:
            if self._turn_tasks.get(turn_id) is task:
                self._turn_tasks.pop(turn_id, None)

        self._task.add_done_callback(discard_completed_task)
        return turn_id

    async def wait_turn(self, turn_id: int) -> str:
        task = self._turn_tasks.get(turn_id)
        if task is not None:
            await task
        elif turn_id not in self._response_text:
            raise ValueError(f"unknown turn: {turn_id}")
        round_id = self._round_id(turn_id)
        snapshot = self.controller.get_round(round_id)
        if snapshot is not None and snapshot.state is RoundState.FAILED:
            failure = next(
                (
                    event
                    for event in reversed(self.controller.events)
                    if event.round_id == round_id and event.state is RoundState.FAILED
                ),
                None,
            )
            message = "turn failed" if failure is None else str(failure.data.get("error", "turn failed"))
            raise RuntimeError(message)
        return self._response_text.get(turn_id, "")

    async def start_utterance(
        self,
        pre_roll: tuple[PcmFrame, ...] = (),
        *,
        reason: str = "user_speech",
    ) -> UtteranceStartResult:
        if self._closed:
            raise RuntimeError("session is closed")
        self.provider_lifecycle.require_ready()
        await self._emit_ready()
        if self.active_turn_id is not None and not self.turn_policy.allow_speech_interruptions:
            active_turn_id = self.active_turn_id
            await self._emit(
                TurnPolicyRejectedEvent(
                    session_id=self.session_id,
                    action=TurnPolicyAction.SPEECH_INTERRUPTION,
                    reason="speech interruptions are disabled by policy",
                    turn_id=active_turn_id,
                    round_id=(self._round_id(active_turn_id) if active_turn_id is not None else None),
                )
            )
            return UtteranceStartResult(None, None, None, (), blocked_by_policy=True)
        interrupted = await self.interrupt(reason=reason)
        if self._asr is None:
            return UtteranceStartResult(None, None, interrupted, ())

        self._utterance_id += 1
        turn_id = self._next_turn_id
        self._next_turn_id += 1
        round_id = self._round_id_factory(turn_id)
        self._round_ids[turn_id] = round_id
        self._pending_utterance_turn_id = turn_id
        self.controller.start_round(round_id)
        await self._emit_turn_state(turn_id, round_id, RoundState.CREATED)
        self.controller.transition(round_id, RoundState.TRANSCRIBING)
        await self._emit_turn_state(turn_id, round_id, RoundState.TRANSCRIBING)
        try:
            if isinstance(self._asr, AsyncStreamingAsrProvider):
                self._active_async_asr = await self._asr.open_stream()
                collected: list[SessionTranscript] = []
                for frame in pre_roll:
                    transcript = await self._accept_asr_async(frame)
                    if transcript is not None:
                        collected.append(transcript)
                transcripts = tuple(collected)
            else:
                self._active_asr = self._asr.create_stream()
                transcripts = tuple(
                    transcript for frame in pre_roll if (transcript := self._accept_asr(frame)) is not None
                )
        except Exception as error:
            self._fail_asr(error)
            raise SessionProviderError(ProviderStage.ASR, error) from error
        return UtteranceStartResult(self._utterance_id, turn_id, interrupted, transcripts)

    def accept_audio(self, frame: PcmFrame) -> SessionTranscript | None:
        if self._closed:
            raise RuntimeError("session is closed")
        if self._active_async_asr is not None:
            raise RuntimeError("async ASR provider requires await session.accept_audio_async(frame)")
        if self._active_asr is None:
            return None
        try:
            return self._accept_asr(frame)
        except Exception as error:
            self._fail_asr(error)
            raise SessionProviderError(ProviderStage.ASR, error) from error

    async def accept_audio_async(self, frame: PcmFrame) -> SessionTranscript | None:
        """Feed one canonical frame to either an async or sync streaming ASR provider."""
        if self._closed:
            raise RuntimeError("session is closed")
        if self._active_async_asr is not None:
            try:
                return await self._accept_asr_async(frame)
            except Exception as error:
                self._fail_asr(error)
                raise SessionProviderError(ProviderStage.ASR, error) from error
        if self._active_asr is None:
            return None
        try:
            return self._accept_asr(frame)
        except Exception as error:
            self._fail_asr(error)
            raise SessionProviderError(ProviderStage.ASR, error) from error

    def finish_utterance(self) -> SessionTranscript | None:
        if self._active_async_asr is not None:
            raise RuntimeError("async ASR provider requires await session.finish_utterance_async()")
        stream = self._active_asr
        if stream is None:
            return None
        self._active_asr = None
        try:
            transcript = self._session_transcript(stream.finish())
        except Exception as error:
            self._fail_asr(error)
            raise SessionProviderError(ProviderStage.ASR, error) from error
        return self._finalize_utterance_transcript(transcript)

    async def finish_utterance_async(self) -> SessionTranscript | None:
        """Finish either an async or sync streaming ASR utterance."""
        async_stream = self._active_async_asr
        if async_stream is not None:
            self._active_async_asr = None
            try:
                transcript = self._session_transcript(await async_stream.finish())
            except Exception as error:
                self._fail_asr(error)
                raise SessionProviderError(ProviderStage.ASR, error) from error
            finally:
                with contextlib.suppress(Exception):
                    await async_stream.aclose()
            return self._finalize_utterance_transcript(transcript)
        return self.finish_utterance()

    def _finalize_utterance_transcript(self, transcript: SessionTranscript | None) -> SessionTranscript:
        if transcript is None or not transcript.is_final or not transcript.text.strip():
            contract_error = RuntimeError("ASR returned no final transcript")
            self._fail_asr(contract_error)
            raise SessionProviderError(ProviderStage.ASR, contract_error) from contract_error
        if self._llm is None:
            turn_id = self._pending_utterance_turn_id
            if turn_id is not None:
                round_id = self._round_id(turn_id)
                self.controller.transition(
                    round_id,
                    RoundState.THINKING,
                    data={"transcript": transcript.text.strip()},
                )
                self.controller.transition(round_id, RoundState.COMPLETED)
                self._pending_utterance_turn_id = None
        return transcript

    async def interrupt(self, *, reason: str = "user_speech", force: bool = False) -> int | None:
        task = self._task
        turn_id = self._active_turn_id
        if (
            not force
            and task is not None
            and not task.done()
            and turn_id is not None
            and not self._active_turn_interruptible
        ):
            return None
        if task is None or task.done() or turn_id is None:
            turn_id = self._pending_utterance_turn_id
            if turn_id is None:
                return None
            self._pending_utterance_turn_id = None
            stream = self._active_asr
            self._active_asr = None
            if stream is not None:
                with contextlib.suppress(Exception):
                    stream.reset()
            async_stream = self._active_async_asr
            self._active_async_asr = None
            if async_stream is not None:
                with contextlib.suppress(Exception):
                    await async_stream.reset()
                with contextlib.suppress(Exception):
                    await async_stream.aclose()
            round_id = self._round_id(turn_id)
            active = self.controller.active_round
            if active is not None and active.round_id == round_id:
                self.controller.interrupt(round_id, reason=reason)
            self.playback.interrupt(round_id)
            await self._emit(TurnCancelledEvent(self.session_id, turn_id, round_id, reason))
            await self._emit_turn_state(turn_id, round_id, RoundState.INTERRUPTED)
            return turn_id
        self._generation += 1
        round_id = self._round_id(turn_id)
        active = self.controller.active_round
        if active is not None and active.round_id == round_id:
            self.controller.interrupt(round_id, reason=reason)
        self.playback.interrupt(round_id)
        tts_stream = self._active_tts_stream
        if tts_stream is not None:
            with contextlib.suppress(Exception):
                await tts_stream.cancel()
        tool_task = self._active_tool_task
        if tool_task is not None and not tool_task.done():
            tool_task.cancel()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        self._task = None
        self._active_turn_id = None
        self._active_turn_interruptible = True
        self._reconcile_interrupted_history(turn_id, round_id)
        await self._mark_latency(turn_id, "turn_interrupted")
        await self._emit(TurnCancelledEvent(self.session_id, turn_id, round_id, reason))
        await self._emit_turn_state(turn_id, round_id, RoundState.INTERRUPTED)
        return turn_id

    def _reconcile_interrupted_history(self, turn_id: int, round_id: str) -> None:
        """Write confirmed client-played text of an interrupted turn into history."""
        if not self.turn_policy.record_interrupted_played_history or not self._conversation_history_turns:
            return
        played_text = self.playback.snapshot(round_id).played_text.strip()
        user_transcript = self._turn_transcripts.get(turn_id, "").strip()
        if not played_text or not user_transcript:
            return
        self._conversation_history.append(
            ConversationTurn(user_transcript, f"{played_text} [interrupted]")
        )
        del self._conversation_history[: -self._conversation_history_turns]

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._queued_transcripts.clear()
        await self.interrupt(reason="session_closed", force=True)
        if self._active_asr is not None:
            self._active_asr.finish()
            self._active_asr = None
        if self._active_async_asr is not None:
            with contextlib.suppress(Exception):
                await self._active_async_asr.aclose()
            self._active_async_asr = None
        if self._background_tasks:
            pending = tuple(self._background_tasks)
            for bg_task in pending:
                if not bg_task.done():
                    bg_task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            self._background_tasks.clear()
        if self._close_provider_lifecycle:
            await self.provider_lifecycle.aclose()
        await self._emit(SessionLifecycleEvent(self.session_id, SessionLifecycleState.CLOSED))
        await self._event_delivery.close()

    async def acknowledge_played(self, turn_id: int, frame_id: str) -> PlaybackSnapshot:
        snapshot = self.playback.acknowledge_played(self._round_id(turn_id), frame_id)
        await self._mark_latency(turn_id, "playback_first_ended")
        await self._emit(self._playback_event(turn_id, snapshot))
        return snapshot

    async def acknowledge_playback_started(self, turn_id: int, frame_id: str) -> None:
        """Record the transport's first scheduled playback callback for a turn."""
        self.playback.require_sent(self._round_id(turn_id), frame_id)
        await self._mark_latency(turn_id, "playback_first_started")

    def _spawn_tts_task(
        self,
        turn_id: int,
        generation: int,
        round_id: str,
        *,
        use_streaming_input_tts: bool,
    ) -> tuple[asyncio.Queue[str | None] | None, asyncio.Task[None] | None]:
        if self._tts is None:
            return None, None
        sentence_queue: asyncio.Queue[str | None] = asyncio.Queue()
        tts_coro = (
            self._run_tts_streaming_input(turn_id, generation, round_id, sentence_queue)
            if use_streaming_input_tts
            else self._run_tts(turn_id, generation, round_id, sentence_queue)
        )
        tts_task = asyncio.create_task(
            tts_coro,
            name=f"agent-session-tts:{turn_id}",
        )
        owner_task = asyncio.current_task()

        def cancel_on_tts_failure(task: asyncio.Task[None]) -> None:
            if self._provider_failure(task) is not None and owner_task is not None:
                owner_task.cancel()

        tts_task.add_done_callback(cancel_on_tts_failure)
        return sentence_queue, tts_task

    async def _run_tool_loop(
        self,
        *,
        turn_id: int,
        generation: int,
        round_id: str,
        history: tuple[ConversationTurn, ...],
        llm_transcript: str,
        sentence_queue: asyncio.Queue[str | None] | None,
        emit_text_chunk: Callable[[str], Awaitable[bool]],
        get_text: Callable[[], str],
    ) -> bool:
        assert isinstance(self._llm, ToolCallingLLMProvider)
        tool_exchanges: list[ToolExchange] = []
        for tool_round in range(self.turn_policy.max_tool_rounds + 1):
            pending_calls: list[ToolCall] = []
            length_capped = False
            tool_stream = self._llm.stream_with_tools(
                history,
                llm_transcript,
                self._tools,
                tuple(tool_exchanges),
            )
            async for item in tool_stream:
                if not self._accepts(generation, round_id, ProviderStage.LLM):
                    return False
                if isinstance(item, ToolCall):
                    pending_calls.append(item)
                else:
                    should_continue = await emit_text_chunk(item)
                    if not should_continue:
                        length_capped = True
                        break
            if length_capped or not pending_calls or tool_round >= self.turn_policy.max_tool_rounds:
                break
            for call in pending_calls:
                if not self._accepts(generation, round_id, ProviderStage.LLM):
                    return False
                await self._emit(
                    ToolCallEvent(
                        session_id=self.session_id,
                        turn_id=turn_id,
                        round_id=round_id,
                        call_id=call.call_id,
                        name=call.name,
                        arguments=call.arguments,
                    )
                )

                async def emit_filler(filler: str) -> None:
                    if not self._accepts(generation, round_id, ProviderStage.LLM):
                        return
                    if sentence_queue is not None:
                        await self._mark_latency(turn_id, "llm_first_sentence")
                        await sentence_queue.put(filler)
                    await self._emit(
                        AssistantTextEvent(self.session_id, turn_id, round_id, filler, get_text(), False)
                    )

                result = await self._execute_tool(call, on_slow_tool=emit_filler)
                if not self._accepts(generation, round_id, ProviderStage.LLM):
                    return False
                await self._emit(
                    ToolResultEvent(
                        session_id=self.session_id,
                        turn_id=turn_id,
                        round_id=round_id,
                        call_id=result.call_id,
                        name=result.name,
                        output=result.output,
                        is_error=result.is_error,
                    )
                )
                tool_exchanges.append(ToolExchange(call=call, result=result))
        return True

    async def _run_direct_stream(
        self,
        *,
        generation: int,
        round_id: str,
        history: tuple[ConversationTurn, ...],
        llm_transcript: str,
        emit_text_chunk: Callable[[str], Awaitable[bool]],
    ) -> bool:
        assert self._llm is not None
        if isinstance(self._llm, ConversationalLLMProvider):
            response_stream = self._llm.stream_conversation(history, llm_transcript)
        else:
            response_stream = self._llm.stream(self._contextual_prompt(history, llm_transcript))
        async for chunk in response_stream:
            if not self._accepts(generation, round_id, ProviderStage.LLM):
                return False
            should_continue = await emit_text_chunk(chunk)
            if not should_continue:
                break
        return True

    async def _cleanup_turn_tasks(
        self,
        generation: int,
        tts_task: asyncio.Task[None] | None,
    ) -> None:
        self._tool_running = False
        if self._active_tool_task is not None and not self._active_tool_task.done():
            self._active_tool_task.cancel()
            with contextlib.suppress(BaseException):
                await self._active_tool_task
        self._active_tool_task = None
        if tts_task is not None:
            if not tts_task.done():
                tts_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, _ProviderExecutionError):
                await tts_task
        current = asyncio.current_task()
        if generation == self._generation and self._task is current:
            self._task = None
            self._active_turn_id = None
            self._active_turn_interruptible = True
            if not self._closed and self._queued_transcripts:
                queued = list(self._queued_transcripts)
                self._queued_transcripts.clear()
                merged_text = " ".join(item[0] for item in queued).strip()
                milestones = queued[-1][1]
                if merged_text:
                    async def _dispatch_queued() -> None:
                        if self._closed:
                            return
                        with contextlib.suppress(Exception):
                            await self.start_turn(merged_text, initial_milestones=milestones)

                    bg_task = asyncio.create_task(_dispatch_queued(), name="agent-session-queued-turn")
                    self._background_tasks.add(bg_task)
                    bg_task.add_done_callback(self._background_tasks.discard)

    async def _run(self, turn_id: int, generation: int, round_id: str, transcript: str) -> None:
        text = ""
        use_streaming_input_tts = (
            self._tts is not None
            and isinstance(self._tts, StreamingInputTTSProvider)
            and self._tts.capabilities.streaming_input
        )
        sentence_buffer = SentenceBuffer(max_chars=self.turn_policy.tts_sentence_max_chars)
        sentence_queue, tts_task = self._spawn_tts_task(
            turn_id,
            generation,
            round_id,
            use_streaming_input_tts=use_streaming_input_tts,
        )
        try:
            await self._mark_latency(turn_id, "llm_started")
            await self._emit(AssistantTextEvent(self.session_id, turn_id, round_id, "", "", False))
            if self._llm is None:  # pragma: no cover - start_turn enforces this
                raise RuntimeError("session has no llm provider")
            history = tuple(self._conversation_history)
            llm_transcript = await self._augment_transcript(transcript)
            if not self._accepts(generation, round_id, ProviderStage.LLM):
                return
            max_chars = self.turn_policy.max_response_chars

            async def emit_text_chunk(raw_chunk: str) -> bool:
                nonlocal text
                chunk = raw_chunk
                capped = False
                if max_chars is not None:
                    remaining = max_chars - len(text)
                    if remaining <= 0:
                        return False
                    if len(chunk) > remaining:
                        chunk = chunk[:remaining]
                        capped = True
                text += chunk
                self._response_text[turn_id] = text
                if chunk:
                    await self._mark_latency(turn_id, "llm_first_text")
                await self._emit(AssistantTextEvent(self.session_id, turn_id, round_id, chunk, text, False))
                if sentence_queue is not None:
                    if use_streaming_input_tts:
                        if chunk:
                            await self._mark_latency(turn_id, "llm_first_sentence")
                            await sentence_queue.put(chunk)
                    else:
                        for sentence in sentence_buffer.push(chunk):
                            await self._mark_latency(turn_id, "llm_first_sentence")
                            await sentence_queue.put(sentence)
                return not capped

            if self._tools and isinstance(self._llm, ToolCallingLLMProvider):
                accepted = await self._run_tool_loop(
                    turn_id=turn_id,
                    generation=generation,
                    round_id=round_id,
                    history=history,
                    llm_transcript=llm_transcript,
                    sentence_queue=sentence_queue,
                    emit_text_chunk=emit_text_chunk,
                    get_text=lambda: text,
                )
            else:
                accepted = await self._run_direct_stream(
                    generation=generation,
                    round_id=round_id,
                    history=history,
                    llm_transcript=llm_transcript,
                    emit_text_chunk=emit_text_chunk,
                )
            if not accepted or not self._accepts(generation, round_id, ProviderStage.LLM):
                return
            if sentence_queue is not None:
                if not use_streaming_input_tts:
                    tail = sentence_buffer.flush()
                    if tail is not None:
                        await self._mark_latency(turn_id, "llm_first_sentence")
                        await sentence_queue.put(tail)
                await sentence_queue.put(None)
            await self._emit(AssistantTextEvent(self.session_id, turn_id, round_id, "", text, True))
            await self._mark_latency(turn_id, "llm_final")
            if tts_task is not None:
                await tts_task
            if text.strip():
                if self._conversation_history_turns:
                    self._conversation_history.append(ConversationTurn(transcript, text))
                    del self._conversation_history[: -self._conversation_history_turns]
                self._schedule_memory_record(transcript, text)
            if self.controller.active_round is not None:
                self.controller.transition(round_id, RoundState.COMPLETED)
                await self._emit_turn_state(turn_id, round_id, RoundState.COMPLETED)
        except asyncio.CancelledError:
            failure = self._provider_failure(tts_task)
            if failure is not None:
                await self._fail_turn(round_id, failure.stage, failure.error)
                return
            raise
        except _ProviderExecutionError as error:
            await self._fail_turn(round_id, error.stage, error.error)
        except Exception as error:
            await self._fail_turn(round_id, ProviderStage.LLM, error)
        finally:
            await self._cleanup_turn_tasks(generation, tts_task)

    async def _augment_transcript(self, transcript: str) -> str:
        if self._knowledge is None and self._memory is None:
            return transcript

        timeout_s = self.turn_policy.knowledge_timeout_s

        async def _fetch_knowledge() -> tuple[KnowledgeChunk, ...]:
            if self._knowledge is None:
                return ()
            try:
                return await asyncio.wait_for(
                    self._knowledge.retrieve(transcript, top_k=self.turn_policy.knowledge_top_k),
                    timeout=timeout_s,
                )
            except Exception:
                return ()

        async def _fetch_memory() -> tuple[MemoryFact, ...]:
            if self._memory is None:
                return ()
            try:
                return await asyncio.wait_for(
                    self._memory.recall(transcript, limit=self.turn_policy.memory_recall_limit),
                    timeout=timeout_s,
                )
            except Exception:
                return ()

        chunks, facts = await asyncio.gather(_fetch_knowledge(), _fetch_memory())
        if not chunks and not facts:
            return transcript

        sections: list[str] = []
        if facts:
            fact_lines = [f"- {f.key}: {f.value}" for f in facts]
            sections.append("[用户长期记忆]\n" + "\n".join(fact_lines))
        if chunks:
            chunk_lines = [f"- {c.title} ({c.source}): {c.content}" for c in chunks]
            sections.append("[参考知识]\n" + "\n".join(chunk_lines))
        sections.append(f"[用户当前输入]\n{transcript}")
        return "\n\n".join(sections)

    def _schedule_memory_record(self, user_text: str, assistant_text: str) -> None:
        if self._memory is None:
            return
        memory = self._memory

        async def _record() -> None:
            with contextlib.suppress(Exception):
                await memory.record_turn(user_text, assistant_text)

        bg_task = asyncio.create_task(_record(), name="agent-session-memory-record")
        self._background_tasks.add(bg_task)
        bg_task.add_done_callback(self._background_tasks.discard)

    async def _execute_tool(
        self,
        call: ToolCall,
        *,
        on_slow_tool: Callable[[str], Awaitable[None]] | None = None,
    ) -> ToolResult:
        tool = self._tool_map.get(call.name)
        if tool is None:
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                output=f"Unknown tool: {call.name}",
                is_error=True,
            )

        async def _invoke() -> str:
            raw = tool.handler(call.arguments)
            if inspect.isawaitable(raw):
                return str(await raw)
            return str(raw)

        self._tool_running = True
        task = asyncio.create_task(_invoke(), name=f"agent-session-tool:{call.name}")
        self._active_tool_task = task
        filler_task: asyncio.Task[None] | None = None
        filler_text = self.turn_policy.tool_filler_text
        if filler_text and on_slow_tool is not None:
            delay_s = self.turn_policy.tool_filler_delay_s

            async def _emit_filler_later() -> None:
                await asyncio.sleep(delay_s)
                if not task.done():
                    await on_slow_tool(filler_text)

            filler_task = asyncio.create_task(
                _emit_filler_later(),
                name=f"agent-session-tool-filler:{call.name}",
            )
        try:
            output = await asyncio.wait_for(task, timeout=self.turn_policy.tool_timeout_s)
            return ToolResult(call_id=call.call_id, name=call.name, output=output, is_error=False)
        except (TimeoutError, asyncio.TimeoutError):
            if not task.done():
                task.cancel()
                with contextlib.suppress(BaseException):
                    await task
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                output=f"Tool timed out after {self.turn_policy.tool_timeout_s:.1f}s",
                is_error=True,
            )
        except asyncio.CancelledError:
            if not task.done():
                task.cancel()
            raise
        except Exception as error:
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                output=f"Tool error: {error}",
                is_error=True,
            )
        finally:
            if filler_task is not None and not filler_task.done():
                filler_task.cancel()
                with contextlib.suppress(BaseException):
                    await filler_task
            self._tool_running = False
            if self._active_tool_task is task:
                self._active_tool_task = None

    @staticmethod
    def _contextual_prompt(history: tuple[ConversationTurn, ...], transcript: str) -> str:
        if not history:
            return transcript
        lines = ["以下是同一段连续对话。请结合上下文回答当前用户。"]
        for turn in history:
            lines.extend((f"用户：{turn.user}", f"助手：{turn.assistant}"))
        lines.append(f"当前用户：{transcript}")
        return "\n".join(lines)

    async def _run_tts(
        self,
        turn_id: int,
        generation: int,
        round_id: str,
        queue: asyncio.Queue[str | None],
    ) -> None:
        if self._tts is None or self._emit_audio is None:
            return
        if not isinstance(self._tts, TTSProvider):
            raise _ProviderExecutionError(
                ProviderStage.TTS,
                RuntimeError("TTS provider must implement synthesize or streaming_input open_stream"),
            )
        try:
            while True:
                sentence = await queue.get()
                if sentence is None:
                    return
                async for frame in self._tts.synthesize(sentence, round_id=round_id):
                    if not await self._deliver_tts_frame(turn_id, generation, round_id, frame):
                        return
        except asyncio.CancelledError:
            raise
        except Exception as error:
            raise _ProviderExecutionError(ProviderStage.TTS, error) from error

    async def _run_tts_streaming_input(
        self,
        turn_id: int,
        generation: int,
        round_id: str,
        queue: asyncio.Queue[str | None],
    ) -> None:
        if self._tts is None or self._emit_audio is None or not isinstance(self._tts, StreamingInputTTSProvider):
            return
        stream: StreamingTtsStream | None = None
        feeder: asyncio.Task[None] | None = None
        try:
            stream = await self._tts.open_stream(round_id=round_id)
            self._active_tts_stream = stream

            async def feed_text() -> None:
                assert stream is not None
                while True:
                    chunk = await queue.get()
                    if chunk is None:
                        await stream.flush()
                        return
                    await stream.send_text(chunk)

            feeder = asyncio.create_task(feed_text(), name=f"agent-session-tts-feed:{turn_id}")
            async for frame in stream.frames():
                if not await self._deliver_tts_frame(turn_id, generation, round_id, frame):
                    return
            await feeder
        except asyncio.CancelledError:
            if stream is not None:
                with contextlib.suppress(Exception):
                    await stream.cancel()
            raise
        except Exception as error:
            raise _ProviderExecutionError(ProviderStage.TTS, error) from error
        finally:
            if feeder is not None and not feeder.done():
                feeder.cancel()
                with contextlib.suppress(BaseException):
                    await feeder
            if stream is not None:
                if self._active_tts_stream is stream:
                    self._active_tts_stream = None
                with contextlib.suppress(Exception):
                    await stream.aclose()

    async def _deliver_tts_frame(
        self,
        turn_id: int,
        generation: int,
        round_id: str,
        frame: AudioFrame,
    ) -> bool:
        if self._emit_audio is None:
            return False
        if not self._accepts(generation, round_id, ProviderStage.TTS):
            return False
        self.playback.record_generated(frame)
        active = self.controller.active_round
        if active is not None and active.state is RoundState.THINKING:
            self.controller.transition(round_id, RoundState.SPEAKING)
            await self._emit_turn_state(turn_id, round_id, RoundState.SPEAKING)
        await self._mark_latency(turn_id, "tts_first_audio")
        await self._emit_audio(frame)
        if not self._accepts(generation, round_id, ProviderStage.TTS):
            return False
        self.playback.record_sent(round_id, frame.frame_id)
        await self._mark_latency(turn_id, "audio_first_sent")
        await self._emit(self._playback_event(turn_id, self.playback.snapshot(round_id)))
        return True

    def _accepts(self, generation: int, round_id: str, stage: ProviderStage) -> bool:
        if generation != self._generation:
            self.controller.accepts_provider_event(round_id, source=stage.value)
            return False
        return self.controller.accepts_provider_event(round_id, source=stage.value)

    async def _fail_turn(self, round_id: str, stage: ProviderStage, error: Exception) -> None:
        active = self.controller.active_round
        if active is None or active.round_id != round_id:
            return
        self.controller.fail(round_id, stage=stage.value, error=str(error))
        turn_id = self._turn_id_for_round(round_id)
        await self._emit(
            SessionErrorEvent(
                session_id=self.session_id,
                stage=stage,
                message=str(error),
                turn_id=turn_id,
                round_id=round_id,
            )
        )
        if turn_id is not None:
            await self._emit_turn_state(turn_id, round_id, RoundState.FAILED)

    @staticmethod
    def _provider_failure(
        task: asyncio.Task[None] | None,
    ) -> _ProviderExecutionError | None:
        if task is None or not task.done() or task.cancelled():
            return None
        error = task.exception()
        return error if isinstance(error, _ProviderExecutionError) else None

    async def _mark_latency(self, turn_id: int, milestone: str) -> None:
        snapshot = self._latency.mark(turn_id, milestone)
        if snapshot is not None:
            await self._emit(
                snapshot.as_event(
                    session_id=self.session_id,
                    round_id=self._round_id(turn_id),
                )
            )

    def _accept_asr(self, frame: PcmFrame) -> SessionTranscript | None:
        if self._active_asr is None:
            return None
        return self._session_transcript(self._active_asr.accept(frame))

    async def _accept_asr_async(self, frame: PcmFrame) -> SessionTranscript | None:
        if self._active_async_asr is None:
            return None
        return self._session_transcript(await self._active_async_asr.send_audio(frame))

    def _session_transcript(self, update: TranscriptUpdate | None) -> SessionTranscript | None:
        if update is None:
            return None
        return SessionTranscript(self._utterance_id, update.text, update.is_final)

    def _fail_asr(self, error: Exception) -> None:
        turn_id = self._pending_utterance_turn_id
        self._active_asr = None
        self._active_async_asr = None
        self._pending_utterance_turn_id = None
        if turn_id is None:
            return
        round_id = self._round_id(turn_id)
        active = self.controller.active_round
        if active is not None and active.round_id == round_id:
            self.controller.fail(round_id, stage=ProviderStage.ASR.value, error=str(error))

    def _round_id(self, turn_id: int) -> str:
        return self._round_ids.get(turn_id, self._round_id_factory(turn_id))

    def _playback_event(self, turn_id: int, snapshot: PlaybackSnapshot) -> PlaybackStateEvent:
        return PlaybackStateEvent(
            session_id=self.session_id,
            turn_id=turn_id,
            round_id=self._round_id(turn_id),
            generated_ms=snapshot.generated_ms,
            sent_ms=snapshot.sent_ms,
            played_ms=snapshot.played_ms,
            generated_frames=snapshot.generated_frames,
            sent_frames=snapshot.sent_frames,
            played_frames=snapshot.played_frames,
            played_text=snapshot.played_text,
            interrupted=snapshot.interrupted,
        )

    async def _emit_turn_state(self, turn_id: int, round_id: str, state: RoundState) -> None:
        await self._emit(TurnStateEvent(self.session_id, turn_id, round_id, state))

    async def _emit_ready(self) -> None:
        if self._ready_emitted:
            return
        await self._emit(SessionLifecycleEvent(self.session_id, SessionLifecycleState.READY))
        self._ready_emitted = True

    def _turn_id_for_round(self, round_id: str) -> int | None:
        return next(
            (turn_id for turn_id, known_round_id in self._round_ids.items() if known_round_id == round_id),
            None,
        )
