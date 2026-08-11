"""Session orchestration across providers, rounds, and playback."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from open_voice_agent.runtime.audio import AudioFrame
from open_voice_agent.runtime.cancellation import CancellationReport, CancellationScope
from open_voice_agent.runtime.events import RoundState
from open_voice_agent.runtime.playback import PlaybackLedger, PlaybackSnapshot
from open_voice_agent.runtime.provider_lifecycle import ProviderBinding, ProviderLifecycleManager
from open_voice_agent.runtime.providers import LLMProvider, ProviderStage, TTSProvider, UtteranceASRProvider
from open_voice_agent.runtime.round_controller import RoundController

AudioSink = Callable[[AudioFrame], Awaitable[None]]


class EmptyTranscriptError(RuntimeError):
    """Raised when ASR produces no usable transcript."""


@dataclass(frozen=True, slots=True)
class RoundResult:
    round_id: str
    transcript: str
    response_text: str
    playback: PlaybackSnapshot


class SessionRuntime:
    """Run one active conversational round at a time within a session."""

    def __init__(
        self,
        session_id: str,
        *,
        asr: UtteranceASRProvider,
        llm: LLMProvider,
        tts: TTSProvider,
        audio_sink: AudioSink,
        own_providers: bool = False,
    ) -> None:
        self.controller = RoundController(session_id)
        self.playback = PlaybackLedger()
        self._asr = asr
        self._llm = llm
        self._tts = tts
        self._audio_sink = audio_sink
        self.provider_lifecycle = ProviderLifecycleManager(
            (
                ProviderBinding(ProviderStage.ASR, asr, owned=own_providers),
                ProviderBinding(ProviderStage.LLM, llm, owned=own_providers),
                ProviderBinding(ProviderStage.TTS, tts, owned=own_providers),
            )
        )
        self._scopes: dict[str, CancellationScope] = {}
        self._closed = False

    @property
    def is_closed(self) -> bool:
        return self._closed

    def start_round(self, round_id: str, audio: bytes) -> asyncio.Task[RoundResult]:
        if self._closed:
            raise RuntimeError("session is closed")
        self.provider_lifecycle.require_ready()
        self.controller.start_round(round_id)
        scope = CancellationScope(round_id)
        task = asyncio.create_task(self._run_round(round_id, audio), name=f"voice-round:{round_id}")
        scope.add(task)
        self._scopes[round_id] = scope
        return task

    async def interrupt_active(
        self,
        *,
        reason: str = "user_speech",
        timeout_s: float = 1.0,
    ) -> CancellationReport:
        active = self.controller.active_round
        if active is None:
            return CancellationReport(requested=0, completed=0, pending=0)
        self.controller.interrupt(active.round_id, reason=reason)
        self.playback.interrupt(active.round_id)
        return await self._scopes[active.round_id].cancel(timeout_s=timeout_s)

    def acknowledge_played(self, round_id: str, frame_id: str) -> PlaybackSnapshot:
        self.playback.acknowledge_played(round_id, frame_id)
        return self.playback.snapshot(round_id)

    async def close(self, *, timeout_s: float = 1.0) -> CancellationReport:
        if self._closed:
            return CancellationReport(requested=0, completed=0, pending=0)
        self._closed = True
        cancellation = await self.interrupt_active(reason="session_closed", timeout_s=timeout_s)
        await self.provider_lifecycle.aclose()
        return cancellation

    async def warmup(self) -> None:
        """Prepare providers that explicitly advertise a warmup lifecycle."""
        if self._closed:
            raise RuntimeError("session is closed")
        await self.provider_lifecycle.warmup()

    async def _run_round(self, round_id: str, audio: bytes) -> RoundResult:
        transcript = ""
        response_parts: list[str] = []
        try:
            self.controller.transition(round_id, RoundState.TRANSCRIBING)
            transcript = (await self._asr.transcribe(audio)).strip()
            if not self.controller.accepts_provider_event(round_id, source="asr"):
                return self._result(round_id, transcript, response_parts)
            if not transcript:
                raise EmptyTranscriptError("ASR returned an empty transcript")

            self.controller.transition(round_id, RoundState.THINKING, data={"transcript": transcript})
            first_audio = True
            async for text in self._llm.stream(transcript):
                if not self.controller.accepts_provider_event(round_id, source="llm"):
                    return self._result(round_id, transcript, response_parts)
                if not text:
                    continue
                response_parts.append(text)
                async for frame in self._tts.synthesize(text, round_id=round_id):
                    if not self.controller.accepts_provider_event(round_id, source="tts"):
                        return self._result(round_id, transcript, response_parts)
                    self.playback.record_generated(frame)
                    if first_audio:
                        self.controller.transition(round_id, RoundState.SPEAKING)
                        first_audio = False
                    await self._audio_sink(frame)
                    if not self.controller.accepts_provider_event(round_id, source="transport"):
                        return self._result(round_id, transcript, response_parts)
                    self.playback.record_sent(round_id, frame.frame_id)

            if self.controller.active_round is not None:
                self.controller.transition(round_id, RoundState.COMPLETED)
            return self._result(round_id, transcript, response_parts)
        except asyncio.CancelledError:
            active = self.controller.active_round
            if active is not None and active.round_id == round_id:
                self.controller.interrupt(round_id, reason="task_cancelled")
                self.playback.interrupt(round_id)
            raise
        except Exception as error:
            active = self.controller.active_round
            if active is not None and active.round_id == round_id:
                self.controller.fail(round_id, stage=active.state.value, error=str(error))
            raise
        finally:
            self._scopes.pop(round_id, None)

    def _result(self, round_id: str, transcript: str, response_parts: list[str]) -> RoundResult:
        return RoundResult(
            round_id=round_id,
            transcript=transcript,
            response_text="".join(response_parts),
            playback=self.playback.snapshot(round_id),
        )
