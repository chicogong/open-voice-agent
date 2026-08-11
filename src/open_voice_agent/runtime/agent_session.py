"""Transport-neutral streaming response session with one active turn."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping

from open_voice_agent.runtime.audio import AudioFrame
from open_voice_agent.runtime.events import RoundState
from open_voice_agent.runtime.latency import TurnLatencyTracker
from open_voice_agent.runtime.playback import PlaybackLedger, PlaybackSnapshot
from open_voice_agent.runtime.provider_lifecycle import (
    ProviderBinding,
    ProviderLifecycleManager,
)
from open_voice_agent.runtime.providers import LLMProvider, ProviderStage, TTSProvider
from open_voice_agent.runtime.round_controller import RoundController
from open_voice_agent.tts.sentences import SentenceBuffer

SessionEmitter = Callable[[dict[str, object]], Awaitable[None]]
AudioEmitter = Callable[[AudioFrame], Awaitable[None]]
RoundIdFactory = Callable[[int], str]


class _ProviderExecutionError(RuntimeError):
    def __init__(self, stage: ProviderStage, error: Exception) -> None:
        self.stage = stage
        self.error = error
        super().__init__(str(error))


class AgentSession:
    """Own streaming LLM/TTS turns independently from any transport."""

    def __init__(
        self,
        session_id: str,
        *,
        llm: LLMProvider,
        emit: SessionEmitter,
        tts: TTSProvider | None = None,
        emit_audio: AudioEmitter | None = None,
        own_providers: bool = False,
        provider_lifecycle: ProviderLifecycleManager | None = None,
        close_provider_lifecycle: bool | None = None,
        latency: TurnLatencyTracker | None = None,
        round_id_factory: RoundIdFactory | None = None,
    ) -> None:
        if (tts is None) != (emit_audio is None):
            raise ValueError("tts and emit_audio must be configured together")
        if provider_lifecycle is not None and own_providers:
            raise ValueError("own_providers cannot be combined with a shared provider_lifecycle")

        self.controller = RoundController(session_id)
        self.playback = PlaybackLedger()
        self._llm = llm
        self._emit = emit
        self._tts = tts
        self._emit_audio = emit_audio
        self._latency = latency or TurnLatencyTracker()
        self._round_id_factory = round_id_factory or (
            lambda turn_id: f"{session_id}:turn-{turn_id}"
        )
        if provider_lifecycle is None:
            bindings = [ProviderBinding(ProviderStage.LLM, llm, owned=own_providers)]
            if tts is not None:
                bindings.append(ProviderBinding(ProviderStage.TTS, tts, owned=own_providers))
            self.provider_lifecycle = ProviderLifecycleManager(tuple(bindings))
            self._close_provider_lifecycle = (
                True if close_provider_lifecycle is None else close_provider_lifecycle
            )
        else:
            self.provider_lifecycle = provider_lifecycle
            self._close_provider_lifecycle = (
                False if close_provider_lifecycle is None else close_provider_lifecycle
            )

        self._next_turn_id = 1
        self._generation = 0
        self._active_turn_id: int | None = None
        self._task: asyncio.Task[None] | None = None
        self._closed = False

    @property
    def active_turn_id(self) -> int | None:
        if self._task is None or self._task.done():
            return None
        return self._active_turn_id

    @property
    def is_closed(self) -> bool:
        return self._closed

    async def warmup(self) -> None:
        if self._closed:
            raise RuntimeError("session is closed")
        await self.provider_lifecycle.warmup()

    async def start_turn(
        self,
        transcript: str,
        *,
        initial_milestones: Mapping[str, int] | None = None,
    ) -> int:
        if self._closed:
            raise RuntimeError("session is closed")
        self.provider_lifecycle.require_ready()
        prompt = transcript.strip()
        if not prompt:
            raise ValueError("transcript must not be empty")

        await self.interrupt(reason="superseded")
        turn_id = self._next_turn_id
        self._next_turn_id += 1
        self._generation += 1
        generation = self._generation
        round_id = self._round_id_factory(turn_id)
        self.controller.start_round(round_id)
        self.controller.transition(round_id, RoundState.THINKING, data={"transcript": prompt})
        self._active_turn_id = turn_id
        snapshot = self._latency.start(turn_id, initial_milestones)
        try:
            await self._emit(snapshot.as_message())
        except Exception as error:
            self.controller.fail(round_id, stage="transport", error=str(error))
            self._active_turn_id = None
            raise
        self._task = asyncio.create_task(
            self._run(turn_id, generation, round_id, prompt),
            name=f"agent-session:{turn_id}",
        )
        return turn_id

    async def interrupt(self, *, reason: str = "user_speech") -> int | None:
        task = self._task
        turn_id = self._active_turn_id
        if task is None or task.done() or turn_id is None:
            return None
        self._generation += 1
        round_id = self._round_id_factory(turn_id)
        active = self.controller.active_round
        if active is not None and active.round_id == round_id:
            self.controller.interrupt(round_id, reason=reason)
        self.playback.interrupt(round_id)
        await self._mark_latency(turn_id, "turn_interrupted")
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        self._task = None
        self._active_turn_id = None
        return turn_id

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self.interrupt(reason="session_closed")
        if self._close_provider_lifecycle:
            await self.provider_lifecycle.aclose()

    async def acknowledge_played(self, turn_id: int, frame_id: str) -> PlaybackSnapshot:
        snapshot = self.playback.acknowledge_played(self._round_id_factory(turn_id), frame_id)
        await self._mark_latency(turn_id, "playback_first_ended")
        await self._emit(self._playback_message(turn_id, snapshot))
        return snapshot

    async def acknowledge_playback_started(self, turn_id: int, frame_id: str) -> None:
        """Record the transport's first scheduled playback callback for a turn."""
        self.playback.require_sent(self._round_id_factory(turn_id), frame_id)
        await self._mark_latency(turn_id, "playback_first_started")

    async def _run(self, turn_id: int, generation: int, round_id: str, transcript: str) -> None:
        text = ""
        sentence_buffer = SentenceBuffer()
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
            await self._emit(
                {"type": "assistant", "turn_id": turn_id, "delta": "", "text": "", "is_final": False}
            )
            async for chunk in self._llm.stream(transcript):
                if not self._accepts(generation, round_id, ProviderStage.LLM):
                    return
                text += chunk
                if chunk:
                    await self._mark_latency(turn_id, "llm_first_text")
                await self._emit(
                    {
                        "type": "assistant",
                        "turn_id": turn_id,
                        "delta": chunk,
                        "text": text,
                        "is_final": False,
                    }
                )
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
            await self._emit(
                {"type": "assistant", "turn_id": turn_id, "delta": "", "text": text, "is_final": True}
            )
            await self._mark_latency(turn_id, "llm_final")
            if tts_task is not None:
                await tts_task
            if self.controller.active_round is not None:
                self.controller.transition(round_id, RoundState.COMPLETED)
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
                    await self._mark_latency(turn_id, "tts_first_audio")
                    await self._emit_audio(frame)
                    if not self._accepts(generation, round_id, ProviderStage.TTS):
                        return
                    self.playback.record_sent(round_id, frame.frame_id)
                    await self._mark_latency(turn_id, "audio_first_sent")
                    await self._emit(self._playback_message(turn_id, self.playback.snapshot(round_id)))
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
        await self._emit({"type": "error", "stage": stage.value, "message": str(error)})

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
            await self._emit(snapshot.as_message())

    @staticmethod
    def _playback_message(turn_id: int, snapshot: PlaybackSnapshot) -> dict[str, object]:
        return {
            "type": "playback_state",
            "turn_id": turn_id,
            "generated_ms": snapshot.generated_ms,
            "sent_ms": snapshot.sent_ms,
            "played_ms": snapshot.played_ms,
            "generated_frames": snapshot.generated_frames,
            "sent_frames": snapshot.sent_frames,
            "played_frames": snapshot.played_frames,
            "played_text": snapshot.played_text,
            "interrupted": snapshot.interrupted,
        }
