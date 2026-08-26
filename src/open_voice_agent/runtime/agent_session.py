"""Transport-neutral streaming response session with one active turn."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace

from open_voice_agent.asr.model import StreamingAsr, StreamingAsrProvider, TranscriptUpdate
from open_voice_agent.runtime.audio import AudioFrame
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
    TurnCancelledEvent,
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
    TTSProvider,
)
from open_voice_agent.runtime.round_controller import RoundController
from open_voice_agent.tts.sentences import SentenceBuffer
from open_voice_agent.vad.frame import PcmFrame

SessionEventSink = Callable[[SessionEvent], Awaitable[None]]
# Compatibility alias for the pre-alpha name. This is one sink, not a bus.
SessionEmitter = SessionEventSink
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
        asr: StreamingAsrProvider | None = None,
        tts: TTSProvider | None = None,
        emit_audio: AudioEmitter | None = None,
        own_providers: bool = False,
        provider_lifecycle: ProviderLifecycleManager | None = None,
        close_provider_lifecycle: bool | None = None,
        latency: TurnLatencyTracker | None = None,
        round_id_factory: RoundIdFactory | None = None,
        turn_policy: TurnPolicy | None = None,
        event_privacy: SessionEventPrivacy | None = None,
        conversation_history_turns: int = 6,
    ) -> None:
        if (tts is None) != (emit_audio is None):
            raise ValueError("tts and emit_audio must be configured together")
        if tts is not None and llm is None:
            raise ValueError("tts requires an llm provider")
        if provider_lifecycle is not None and own_providers:
            raise ValueError("own_providers cannot be combined with a shared provider_lifecycle")
        if conversation_history_turns < 0:
            raise ValueError("conversation_history_turns must not be negative")

        self.session_id = session_id
        self.controller = RoundController(session_id)
        self.playback = PlaybackLedger()
        self._asr = asr
        self._llm = llm
        self._event_delivery = _SessionEventDelivery(emit, event_privacy or SessionEventPrivacy())
        self._emit = self._event_delivery.publish
        self._tts = tts
        self._emit_audio = emit_audio
        self._latency = latency or TurnLatencyTracker()
        self.turn_policy = turn_policy or TurnPolicy()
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
        self._pending_utterance_turn_id: int | None = None
        self._round_ids: dict[int, str] = {}
        self._turn_tasks: dict[int, asyncio.Task[None]] = {}
        self._response_text: dict[int, str] = {}
        self._conversation_history: list[ConversationTurn] = []
        self._conversation_history_turns = conversation_history_turns
        self._generation = 0
        self._active_turn_id: int | None = None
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
            event_privacy=config.event_privacy,
            conversation_history_turns=config.conversation_history_turns,
        )

    @property
    def active_turn_id(self) -> int | None:
        if self._task is None or self._task.done():
            return self._pending_utterance_turn_id
        return self._active_turn_id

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

    async def start_turn(
        self,
        transcript: str,
        *,
        initial_milestones: Mapping[str, int] | None = None,
        round_id: str | None = None,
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
        self._response_text[turn_id] = ""
        active = self.controller.active_round
        if active is None:
            self.controller.start_round(resolved_round_id)
        elif active.round_id != resolved_round_id:
            raise RuntimeError(f"active round does not match: {active.round_id}")
        self._active_turn_id = turn_id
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
            self._active_asr = self._asr.create_stream()
            transcripts = tuple(transcript for frame in pre_roll if (transcript := self._accept_asr(frame)) is not None)
        except Exception as error:
            self._fail_asr(error)
            raise SessionProviderError(ProviderStage.ASR, error) from error
        return UtteranceStartResult(self._utterance_id, turn_id, interrupted, transcripts)

    def accept_audio(self, frame: PcmFrame) -> SessionTranscript | None:
        if self._closed:
            raise RuntimeError("session is closed")
        if self._active_asr is None:
            return None
        try:
            return self._accept_asr(frame)
        except Exception as error:
            self._fail_asr(error)
            raise SessionProviderError(ProviderStage.ASR, error) from error

    def finish_utterance(self) -> SessionTranscript | None:
        stream = self._active_asr
        if stream is None:
            return None
        self._active_asr = None
        try:
            transcript = self._session_transcript(stream.finish())
        except Exception as error:
            self._fail_asr(error)
            raise SessionProviderError(ProviderStage.ASR, error) from error
        if transcript is None or not transcript.is_final or not transcript.text.strip():
            contract_error = RuntimeError("ASR returned no final transcript")
            self._fail_asr(contract_error)
            raise SessionProviderError(ProviderStage.ASR, contract_error) from contract_error
        elif self._llm is None:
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

    async def interrupt(self, *, reason: str = "user_speech") -> int | None:
        task = self._task
        turn_id = self._active_turn_id
        if task is None or task.done() or turn_id is None:
            turn_id = self._pending_utterance_turn_id
            if turn_id is None:
                return None
            self._pending_utterance_turn_id = None
            stream = self._active_asr
            self._active_asr = None
            if stream is not None:
                try:
                    stream.reset()
                except Exception:
                    pass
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
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        self._task = None
        self._active_turn_id = None
        await self._mark_latency(turn_id, "turn_interrupted")
        await self._emit(TurnCancelledEvent(self.session_id, turn_id, round_id, reason))
        await self._emit_turn_state(turn_id, round_id, RoundState.INTERRUPTED)
        return turn_id

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self.interrupt(reason="session_closed")
        if self._active_asr is not None:
            self._active_asr.finish()
            self._active_asr = None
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

    async def _run(self, turn_id: int, generation: int, round_id: str, transcript: str) -> None:
        text = ""
        sentence_buffer = SentenceBuffer(max_chars=self.turn_policy.tts_sentence_max_chars)
        sentence_queue: asyncio.Queue[str | None] | None = None
        tts_task: asyncio.Task[None] | None = None
        if self._tts is not None:
            sentence_queue = asyncio.Queue()
            tts_task = asyncio.create_task(
                self._run_tts(turn_id, generation, round_id, sentence_queue),
                name=f"agent-session-tts:{turn_id}",
            )
            owner_task = asyncio.current_task()

            def cancel_on_tts_failure(task: asyncio.Task[None]) -> None:
                if self._provider_failure(task) is not None and owner_task is not None:
                    owner_task.cancel()

            tts_task.add_done_callback(cancel_on_tts_failure)
        try:
            await self._mark_latency(turn_id, "llm_started")
            await self._emit(AssistantTextEvent(self.session_id, turn_id, round_id, "", "", False))
            if self._llm is None:  # pragma: no cover - start_turn enforces this
                raise RuntimeError("session has no llm provider")
            history = tuple(self._conversation_history)
            if isinstance(self._llm, ConversationalLLMProvider):
                response_stream = self._llm.stream_conversation(history, transcript)
            else:
                response_stream = self._llm.stream(self._contextual_prompt(history, transcript))
            async for chunk in response_stream:
                if not self._accepts(generation, round_id, ProviderStage.LLM):
                    return
                text += chunk
                self._response_text[turn_id] = text
                if chunk:
                    await self._mark_latency(turn_id, "llm_first_text")
                await self._emit(AssistantTextEvent(self.session_id, turn_id, round_id, chunk, text, False))
                if sentence_queue is not None:
                    for sentence in sentence_buffer.push(chunk):
                        await self._mark_latency(turn_id, "llm_first_sentence")
                        await sentence_queue.put(sentence)

            if not self._accepts(generation, round_id, ProviderStage.LLM):
                return
            if sentence_queue is not None:
                tail = sentence_buffer.flush()
                if tail is not None:
                    await self._mark_latency(turn_id, "llm_first_sentence")
                    await sentence_queue.put(tail)
                await sentence_queue.put(None)
            await self._emit(AssistantTextEvent(self.session_id, turn_id, round_id, "", text, True))
            await self._mark_latency(turn_id, "llm_final")
            if tts_task is not None:
                await tts_task
            if text.strip() and self._conversation_history_turns:
                self._conversation_history.append(ConversationTurn(transcript, text))
                del self._conversation_history[: -self._conversation_history_turns]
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
            if tts_task is not None:
                if not tts_task.done():
                    tts_task.cancel()
                try:
                    await tts_task
                except (asyncio.CancelledError, _ProviderExecutionError):
                    pass
            current = asyncio.current_task()
            if generation == self._generation and self._task is current:
                self._task = None
                self._active_turn_id = None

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
        try:
            while True:
                sentence = await queue.get()
                if sentence is None:
                    return
                async for frame in self._tts.synthesize(sentence, round_id=round_id):
                    if not self._accepts(generation, round_id, ProviderStage.TTS):
                        return
                    self.playback.record_generated(frame)
                    active = self.controller.active_round
                    if active is not None and active.state is RoundState.THINKING:
                        self.controller.transition(round_id, RoundState.SPEAKING)
                        await self._emit_turn_state(turn_id, round_id, RoundState.SPEAKING)
                    await self._mark_latency(turn_id, "tts_first_audio")
                    await self._emit_audio(frame)
                    if not self._accepts(generation, round_id, ProviderStage.TTS):
                        return
                    self.playback.record_sent(round_id, frame.frame_id)
                    await self._mark_latency(turn_id, "audio_first_sent")
                    await self._emit(self._playback_event(turn_id, self.playback.snapshot(round_id)))
        except asyncio.CancelledError:
            raise
        except Exception as error:
            raise _ProviderExecutionError(ProviderStage.TTS, error) from error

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

    def _session_transcript(self, update: TranscriptUpdate | None) -> SessionTranscript | None:
        if update is None:
            return None
        return SessionTranscript(self._utterance_id, update.text, update.is_final)

    def _fail_asr(self, error: Exception) -> None:
        turn_id = self._pending_utterance_turn_id
        self._active_asr = None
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
