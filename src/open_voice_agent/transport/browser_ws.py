"""Per-connection WebSocket session controller for the local browser voice transport."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import Iterator
from contextlib import suppress
from copy import copy
from dataclasses import dataclass
from itertools import count
from time import monotonic_ns
from typing import Any

from open_voice_agent.asr.model import AsyncStreamingAsrProvider, StreamingAsrProvider
from open_voice_agent.interpreter import SimultaneousTranslator
from open_voice_agent.knowledge import KnowledgeRetriever
from open_voice_agent.llm import OpenAICompatibleLlm
from open_voice_agent.memory import MemoryStore
from open_voice_agent.personas import VoicePersona, get_persona
from open_voice_agent.protocol import (
    AudioFrameMessage,
    BrowserProtocolError,
    BrowserServerMessage,
    ClearVisionMessage,
    ErrorMessage,
    InterruptMessage,
    PlaybackAckMessage,
    PlaybackStartedMessage,
    SetModeMessage,
    SetPersonaMessage,
    SetVisionDetailMessage,
    StopMessage,
    TextTurnMessage,
    TranscriptMessage,
    TranslationMessage,
    UpdateVadConfigMessage,
    VideoFrameMessage,
    parse_control_message,
    parse_hello_message,
    session_event_to_browser_message,
)
from open_voice_agent.runtime.agent_session import (
    AgentSession,
    SessionProviderError,
    SessionTranscript,
)
from open_voice_agent.runtime.audio import AudioFrame
from open_voice_agent.runtime.config import (
    AgentProviders,
    AgentSessionConfig,
    SessionEventPrivacy,
    TurnPolicy,
)
from open_voice_agent.runtime.events import SessionEvent, TurnLatencyEvent
from open_voice_agent.runtime.latency import TurnLatencyLogger
from open_voice_agent.runtime.pending_text import PendingTextBuffer, PendingTextConfig, SemanticEagerness
from open_voice_agent.runtime.playback import PlaybackInvariantError
from open_voice_agent.runtime.provider_lifecycle import ProviderLifecycleManager
from open_voice_agent.runtime.providers import (
    LLMProvider,
    StreamingInputTTSProvider,
    ToolDefinition,
    TTSProvider,
)
from open_voice_agent.runtime.turn_bridge import TurnAction
from open_voice_agent.transport.browser_security import is_valid_ws_origin
from open_voice_agent.transport.browser_vad import (
    BrowserOutput,
    BrowserVadSession,
    ModelFactory,
    SpeechEndAction,
    SpeechFrameAction,
    SpeechStartAction,
    TurnEngineFactory,
)
from open_voice_agent.vad.drc import AudioDRC
from open_voice_agent.vad.frame import PcmFrame
from open_voice_agent.vad.policy import DynamicSilenceConfig
from open_voice_agent.vision import (
    MAX_WS_MESSAGE_BYTES,
    LatestFrameBuffer,
    ScreenPoint,
    VisionFrame,
    build_screen_point_tool,
)


@dataclass(frozen=True, slots=True)
class BrowserWsContext:
    """Immutable application-scoped dependencies shared across browser WebSocket sessions."""

    model_factory: ModelFactory
    asr_provider: StreamingAsrProvider | AsyncStreamingAsrProvider | None
    llm_provider: LLMProvider | None
    tts_provider: TTSProvider | StreamingInputTTSProvider | None
    turn_engine_factory: TurnEngineFactory | None
    provider_lifecycle: ProviderLifecycleManager | None
    knowledge: KnowledgeRetriever | None
    memory: MemoryStore | None
    active_tools: list[ToolDefinition]
    turn_policy: TurnPolicy
    session_ids: Iterator[int]
    vad_profile: str
    mode: str
    source_lang: str
    target_lang: str
    latency_logger: TurnLatencyLogger | None = None
    enable_drc: bool = False


class BrowserWsSession:
    """Stateful per-connection controller bridging browser WebSocket frames and AgentSession."""

    __slots__ = (
        "_active_mode",
        "_agent_session",
        "_ctx",
        "_deferred_barge_in_frames",
        "_min_barge_in_frames",
        "_frame_buffer",
        "_pending_flush_task",
        "_pending_text",
        "_pre_translate_task",
        "_send_lock",
        "_session_llm",
        "_session_tts",
        "_socket",
        "_speech_end_ns",
        "_speech_start_ns",
        "_text_turn_seq",
        "_translator",
        "_vad_session",
        "_vision_attached",
    )

    def __init__(self, socket: Any, ctx: BrowserWsContext) -> None:
        self._socket = socket
        self._ctx = ctx
        self._send_lock = asyncio.Lock()
        self._frame_buffer = LatestFrameBuffer(max_frames=4, max_age_ms=30_000)

        # Keep persona and screen-vision buffers isolated per socket while sharing
        # the underlying inference engines and their application-owned lifecycle.
        self._session_llm = (
            copy(ctx.llm_provider) if hasattr(ctx.llm_provider, "system_prompt") else ctx.llm_provider
        )
        self._vision_attached = isinstance(self._session_llm, OpenAICompatibleLlm)
        if isinstance(self._session_llm, OpenAICompatibleLlm):
            self._session_llm.set_image_supplier(lambda: self._frame_buffer.latest(2))

        self._session_tts = (
            copy(ctx.tts_provider)
            if hasattr(ctx.tts_provider, "speaker_id") or hasattr(ctx.tts_provider, "speed")
            else ctx.tts_provider
        )
        self._vad_session = BrowserVadSession(
            ctx.model_factory,
            asr_enabled=ctx.asr_provider is not None,
            llm_enabled=self._session_llm is not None,
            tts_enabled=self._session_tts is not None,
            knowledge_enabled=ctx.knowledge is not None,
            memory_enabled=ctx.memory is not None,
            tool_names=tuple(t.name for t in ctx.active_tools),
            vad_profile=ctx.vad_profile,
            mode=ctx.mode,
            drc_factory=AudioDRC if ctx.enable_drc else None,
        )
        self._active_mode = ctx.mode
        self._translator = (
            SimultaneousTranslator(
                self._session_llm,
                source_lang=ctx.source_lang,
                target_lang=ctx.target_lang,
            )
            if self._session_llm is not None
            else None
        )
        self._pre_translate_task: asyncio.Task[None] | None = None
        self._speech_start_ns: int | None = None
        self._speech_end_ns: int | None = None
        self._text_turn_seq = count(1)
        self._deferred_barge_in_frames: list[PcmFrame] | None = None
        self._min_barge_in_frames = 1
        self._pending_text = PendingTextBuffer(PendingTextConfig(eagerness=SemanticEagerness.AUTO))
        self._pending_flush_task: asyncio.Task[None] | None = None

        socket_tools = list(ctx.active_tools)
        if self._vision_attached and not any(t.name == "highlight_screen_element" for t in socket_tools):
            socket_tools.append(build_screen_point_tool(self._emit_screen_highlight))

        self._agent_session = (
            AgentSession.from_config(
                AgentSessionConfig(
                    session_id=f"browser-{next(ctx.session_ids)}",
                    # This direct user-facing transport already exposes these
                    # values in WebSocket v1 and opts in explicitly.
                    event_privacy=SessionEventPrivacy(
                        include_played_text=True,
                        include_provider_error_message=True,
                    ),
                    turn_policy=ctx.turn_policy,
                ),
                AgentProviders(
                    asr=ctx.asr_provider,
                    llm=self._session_llm,
                    tts=self._session_tts,
                ),
                emit=self._emit_session,
                emit_audio=self._emit_audio if self._session_tts is not None else None,
                provider_lifecycle=ctx.provider_lifecycle,
                round_id_factory=lambda turn_id: f"browser-turn-{turn_id}",
                turn_engine=ctx.turn_engine_factory() if ctx.turn_engine_factory is not None else None,
                tools=tuple(socket_tools),
                knowledge=ctx.knowledge,
                memory=ctx.memory,
            )
            if ctx.asr_provider is not None or self._session_llm is not None
            else None
        )

    # ── Wire emitters ────────────────────────────────────────────────────

    async def _send_json(self, payload: dict[str, Any]) -> None:
        async with self._send_lock:
            if not self._socket.closed:
                await self._socket.send_json(payload)

    async def _emit(self, message: BrowserServerMessage) -> None:
        await self._send_json(message.as_dict())

    async def _emit_session(self, event: SessionEvent) -> None:
        if isinstance(event, TurnLatencyEvent) and self._ctx.latency_logger is not None:
            self._ctx.latency_logger.record(event)
        message = session_event_to_browser_message(event)
        if message is not None:
            await self._emit(message)

    async def _emit_audio(self, frame: AudioFrame) -> None:
        await self._emit(
            AudioFrameMessage(
                turn_id=int(str(frame.round_id).removeprefix("browser-turn-")),
                frame_id=frame.frame_id,
                encoding="pcm_s16le",
                sample_rate=frame.sample_rate,
                channels=frame.channels,
                sample_width=frame.sample_width,
                duration_ms=frame.duration_ms,
                payload=base64.b64encode(frame.payload).decode("ascii"),
            )
        )

    async def _emit_screen_highlight(self, point: ScreenPoint) -> None:
        await self._send_json(
            {
                "type": "screen_highlight",
                "x": point.x,
                "y": point.y,
                "label": point.label,
            }
        )

    async def _emit_vision_status(self, **extra: Any) -> None:
        await self._send_json(
            {
                "type": "vision_status",
                **self._frame_buffer.status(attached_to_llm=self._vision_attached),
                **extra,
            }
        )

    async def _reject_protocol(self, error: BrowserProtocolError, *, close_code: int = 1003) -> None:
        await self._emit(
            ErrorMessage(
                code=error.code,
                message=str(error),
                supported_versions=error.supported_versions,
            )
        )
        await self._socket.close(code=close_code, message=b"invalid protocol message")

    async def _reject_provider(self, error: SessionProviderError) -> None:
        await self._emit(ErrorMessage(stage=error.stage.value, message=str(error)))
        await self._socket.close(code=1011, message=b"provider failure")

    # ── Persona & interpreter helpers ────────────────────────────────────

    def _apply_persona(self, persona_id: str, *, clear_history: bool = False) -> VoicePersona:
        persona = get_persona(persona_id)
        if self._session_llm is not None and hasattr(self._session_llm, "system_prompt"):
            self._session_llm.system_prompt = persona.system_prompt
        if self._session_tts is not None:
            if hasattr(self._session_tts, "speaker_id"):
                max_speakers = getattr(self._session_tts, "num_speakers", None)
                if max_speakers is None or persona.tts_speaker < max_speakers:
                    self._session_tts.speaker_id = persona.tts_speaker
            if hasattr(self._session_tts, "speed"):
                self._session_tts.speed = persona.tts_speed
        if clear_history and self._agent_session is not None:
            self._agent_session.clear_history()
        return persona

    async def _cancel_pending_flush(self, *, clear_buffer: bool = False) -> None:
        task = self._pending_flush_task
        if task is not None and not task.done():
            task.cancel()
            with suppress(BaseException):
                await task
        self._pending_flush_task = None
        if clear_buffer:
            self._pending_text.clear()

    def _schedule_pending_flush(
        self,
        *,
        utterance_id: int,
        at_ms: int,
        delay_ms: int,
        observed_ns: int,
    ) -> None:
        if self._pending_flush_task is not None and not self._pending_flush_task.done():
            self._pending_flush_task.cancel()

        async def _flush_after_timeout() -> None:
            await asyncio.sleep(delay_ms / 1000.0)
            merged = self._pending_text.flush()
            if merged and self._agent_session is not None and self._session_llm is not None:
                await self._emit(
                    TranscriptMessage(
                        utterance_id=utterance_id,
                        text=merged,
                        is_final=True,
                        at_ms=at_ms,
                    )
                )
                initial = {
                    "speech_start": self._speech_start_ns or observed_ns,
                    "speech_end": self._speech_end_ns or observed_ns,
                    "asr_final": monotonic_ns(),
                }
                await self._agent_session.start_turn(merged, initial_milestones=initial)
                self._speech_start_ns = None
                self._speech_end_ns = None

        self._pending_flush_task = asyncio.create_task(_flush_after_timeout())

    async def _cancel_pre_translate(self) -> None:
        task = self._pre_translate_task
        if task is not None and not task.done():
            task.cancel()
            with suppress(BaseException):
                await task
        self._pre_translate_task = None

    async def _synthesize_translation(self, text: str, utterance_id: int) -> None:
        tts = self._session_tts
        if tts is None or not text.strip():
            return
        round_id = f"browser-turn-{utterance_id}"
        if isinstance(tts, StreamingInputTTSProvider):
            tts_stream = await tts.open_stream(round_id=round_id)
            try:
                await tts_stream.send_text(text)
                await tts_stream.flush()
                async for frame in tts_stream.frames():
                    await self._emit_audio(frame)
            finally:
                await tts_stream.aclose()
        else:
            async for frame in tts.synthesize(text, round_id=round_id):
                await self._emit_audio(frame)

    async def _emit_interpreter_transcript(self, transcript: SessionTranscript) -> None:
        assert self._translator is not None
        translator = self._translator
        if not transcript.is_final:
            await self._cancel_pre_translate()

            async def _run_pre() -> None:
                upd = await translator.pre_translate(transcript.text)
                if upd is not None:
                    await self._emit(
                        TranslationMessage(
                            utterance_id=transcript.utterance_id,
                            source_lang=upd.source_lang,
                            target_lang=upd.target_lang,
                            source_text=upd.source_text,
                            translated_text=upd.translated_text,
                            is_final=False,
                            is_pre_translation=True,
                            latency_ms=upd.latency_ms,
                        )
                    )

            self._pre_translate_task = asyncio.create_task(_run_pre())
            return

        await self._cancel_pre_translate()
        committed = await translator.commit_and_translate(transcript.text, force_final=True)
        for upd in committed:
            await self._emit(
                TranslationMessage(
                    utterance_id=transcript.utterance_id,
                    source_lang=upd.source_lang,
                    target_lang=upd.target_lang,
                    source_text=upd.source_text,
                    translated_text=upd.translated_text,
                    is_final=True,
                    is_pre_translation=False,
                    latency_ms=upd.latency_ms,
                )
            )
            await self._synthesize_translation(upd.translated_text, transcript.utterance_id)
        self._speech_start_ns = None
        self._speech_end_ns = None

    async def _emit_transcript(
        self,
        transcript: SessionTranscript,
        *,
        at_ms: int,
        observed_ns: int,
    ) -> None:
        await self._emit(
            TranscriptMessage(
                utterance_id=transcript.utterance_id,
                text=transcript.text,
                is_final=transcript.is_final,
                at_ms=at_ms,
            )
        )
        if self._active_mode == "interpreter" and self._translator is not None and transcript.text.strip():
            await self._emit_interpreter_transcript(transcript)
            return
        if (
            self._agent_session is not None
            and self._session_llm is not None
            and transcript.is_final
            and transcript.text.strip()
        ):
            initial = {
                "speech_start": self._speech_start_ns or observed_ns,
                "speech_end": self._speech_end_ns or observed_ns,
                "asr_final": observed_ns,
            }
            await self._agent_session.start_turn(
                transcript.text,
                initial_milestones=initial,
            )
            self._speech_start_ns = None
            self._speech_end_ns = None

    # ── VAD action handlers ──────────────────────────────────────────────

    async def _handle_speech_start(self, action: SpeechStartAction) -> None:
        await self._cancel_pending_flush(clear_buffer=False)
        self._speech_start_ns = action.observed_ns
        self._speech_end_ns = None
        agent = self._agent_session
        if agent is None:
            await self._emit(action.message)
            return
        if self._ctx.turn_engine_factory is not None and agent.is_assistant_speaking:
            snr_db = action.message.energy_dbfs - action.message.noise_floor_dbfs
            echo_likely = action.message.probability < 0.72 or snr_db < 14.0
            directive = await agent.evaluate_turn(
                now_ms=action.at_ms,
                speech_active=True,
                echo_likely=echo_likely,
            )
            if directive.action is not TurnAction.INTERRUPT:
                self._deferred_barge_in_frames = list(action.pre_roll)
                await self._emit(action.message)
                return
        self._deferred_barge_in_frames = None
        result = await agent.start_utterance(action.pre_roll)
        # Preserve v1 cancellation-before-speech-start wire order.
        # Provider cancellation has already completed; this is
        # only a transport delivery barrier.
        await agent.wait_event_sink_idle()
        await self._emit(action.message)
        for transcript_update in result.transcripts:
            await self._emit_transcript(
                transcript_update,
                at_ms=action.at_ms,
                observed_ns=action.observed_ns,
            )

    async def _handle_speech_frame(self, action: SpeechFrameAction) -> None:
        agent = self._agent_session
        if agent is None:
            return
        if self._deferred_barge_in_frames is not None:
            self._deferred_barge_in_frames.append(action.frame)
            if agent.is_assistant_speaking:
                if len(self._deferred_barge_in_frames) < self._min_barge_in_frames:
                    return
                directive = await agent.evaluate_turn(
                    now_ms=action.at_ms,
                    speech_active=True,
                )
                if directive.action is not TurnAction.INTERRUPT:
                    return
            buffered = tuple(self._deferred_barge_in_frames)
            self._deferred_barge_in_frames = None
            result = await agent.start_utterance(buffered)
            for transcript_update in result.transcripts:
                await self._emit_transcript(
                    transcript_update,
                    at_ms=action.at_ms,
                    observed_ns=action.observed_ns,
                )
            return
        frame_update = await agent.accept_audio_async(action.frame)
        if frame_update is not None:
            await self._emit_transcript(
                frame_update,
                at_ms=action.at_ms,
                observed_ns=action.observed_ns,
            )

    async def _handle_speech_end(self, action: SpeechEndAction) -> None:
        self._speech_end_ns = action.observed_ns
        if action.message is not None:
            await self._emit(action.message)
        agent = self._agent_session
        if agent is None:
            return
        if self._deferred_barge_in_frames is not None:
            await agent.evaluate_turn(now_ms=action.at_ms, speech_active=False)
            self._deferred_barge_in_frames = None
            return
        if action.frame is not None:
            frame_update = await agent.accept_audio_async(action.frame)
            if frame_update is not None:
                await self._emit_transcript(
                    frame_update,
                    at_ms=action.at_ms,
                    observed_ns=action.observed_ns,
                )
        final_update = await agent.finish_utterance_async()
        if final_update is not None:
            now_ns = monotonic_ns()
            if (
                self._ctx.turn_engine_factory is not None
                and self._active_mode != "interpreter"
                and final_update.text.strip()
            ):
                directive = await agent.evaluate_turn(
                    now_ms=action.at_ms + 600,
                    speech_active=False,
                    transcript=final_update.text,
                    is_final=True,
                )
                if directive.action is TurnAction.WAIT:
                    merged = self._pending_text.push(
                        final_update.text,
                        now_ms=action.at_ms,
                        action=TurnAction.WAIT,
                    )
                    if merged is None:
                        await self._emit(
                            TranscriptMessage(
                                utterance_id=final_update.utterance_id,
                                text=self._pending_text.pending_text or final_update.text,
                                is_final=False,
                                at_ms=action.at_ms,
                            )
                        )
                        timeout_ms = self._pending_text.config.timeout_for(self._pending_text.pending_text)
                        self._schedule_pending_flush(
                            utterance_id=final_update.utterance_id,
                            at_ms=action.at_ms,
                            delay_ms=timeout_ms,
                            observed_ns=now_ns,
                        )
                        return
                    final_update = SessionTranscript(
                        utterance_id=final_update.utterance_id,
                        text=merged,
                        is_final=True,
                    )
                else:
                    merged = self._pending_text.push(
                        final_update.text,
                        now_ms=action.at_ms,
                        action=TurnAction.COMMIT,
                    )
                    if merged:
                        final_update = SessionTranscript(
                            utterance_id=final_update.utterance_id,
                            text=merged,
                            is_final=True,
                        )
            await self._emit_transcript(
                final_update,
                at_ms=action.at_ms,
                observed_ns=now_ns,
            )

    async def _send_responses(self, responses: list[BrowserOutput]) -> None:
        for response in responses:
            if isinstance(response, SpeechStartAction):
                await self._handle_speech_start(response)
            elif isinstance(response, SpeechFrameAction):
                await self._handle_speech_frame(response)
            elif isinstance(response, SpeechEndAction):
                await self._handle_speech_end(response)
            else:
                await self._emit(response)

    # ── Control & message dispatch ───────────────────────────────────────

    async def _handle_control(self, control: Any) -> None:
        if isinstance(control, StopMessage):
            await self._send_responses(self._vad_session.finish())
            await self._socket.close(code=1000, message=b"stream complete")
            return
        if isinstance(control, SetPersonaMessage):
            updated = self._apply_persona(control.persona, clear_history=True)
            await self._send_json({"type": "persona_updated", "persona": updated.as_public_dict()})
            return
        if isinstance(control, SetModeMessage):
            self._active_mode = control.mode
            if self._translator is not None:
                self._translator.configure(
                    source_lang=control.source_lang,
                    target_lang=control.target_lang,
                )
            await self._send_json(
                {
                    "type": "mode_updated",
                    "mode": self._active_mode,
                    "source_lang": self._translator.source_lang if self._translator else self._ctx.source_lang,
                    "target_lang": self._translator.target_lang if self._translator else self._ctx.target_lang,
                }
            )
            return
        if isinstance(control, InterruptMessage):
            await self._cancel_pending_flush(clear_buffer=True)
            await self._cancel_pre_translate()
            if self._agent_session is not None:
                await self._agent_session.interrupt(reason="manual_interrupt")
            return
        if isinstance(control, VideoFrameMessage):
            self._frame_buffer.push(
                VisionFrame(
                    mime_type=control.mime_type,
                    data_base64=control.data,
                    captured_at_ms=control.captured_at_ms,
                    source=control.source,
                    width=control.width,
                    height=control.height,
                    signature=control.signature,
                )
            )
            await self._emit_vision_status()
            return
        if isinstance(control, ClearVisionMessage):
            self._frame_buffer.clear()
            await self._emit_vision_status()
            return
        if isinstance(control, SetVisionDetailMessage):
            if isinstance(self._session_llm, OpenAICompatibleLlm):
                self._session_llm.vision_detail = control.detail
            await self._emit_vision_status(vision_detail=control.detail)
            return
        if isinstance(control, UpdateVadConfigMessage):
            ds_cfg: DynamicSilenceConfig | None = None
            if control.update_dynamic_silence and control.dynamic_silence is not None:
                raw_pts = control.dynamic_silence.get("points")
                pts_kwargs: dict[str, Any] = {}
                if raw_pts is not None:
                    if not isinstance(raw_pts, list) or not raw_pts:
                        raise BrowserProtocolError("invalid_field", "dynamic_silence.points must be a non-empty list")
                    parsed_pts: list[tuple[int, float]] = []
                    for item in raw_pts:
                        if not isinstance(item, list) or len(item) != 2:
                            raise BrowserProtocolError(
                                "invalid_field",
                                "each dynamic_silence point must be [speech_ms, percent]",
                            )
                        parsed_pts.append((int(item[0]), float(item[1])))
                    pts_kwargs["points"] = tuple(parsed_pts)
                for key in ("min_silence_ms", "max_silence_ms"):
                    if key in control.dynamic_silence:
                        val = control.dynamic_silence[key]
                        if isinstance(val, bool) or not isinstance(val, int):
                            raise BrowserProtocolError("invalid_field", f"dynamic_silence.{key} must be an integer")
                        pts_kwargs[key] = val
                for key in ("enable_grow", "enable_shrink"):
                    if key in control.dynamic_silence:
                        pts_kwargs[key] = bool(control.dynamic_silence[key])
                try:
                    ds_cfg = DynamicSilenceConfig(**pts_kwargs)
                except (TypeError, ValueError) as error:
                    raise BrowserProtocolError("invalid_field", str(error)) from error
            try:
                vad_updated = self._vad_session.update_vad_config(
                    end_silence_ms=control.end_silence_ms,
                    dynamic_silence=ds_cfg,
                    update_dynamic_silence=control.update_dynamic_silence,
                )
            except ValueError as error:
                raise BrowserProtocolError("invalid_field", str(error)) from error
            if control.min_barge_in_frames is not None:
                self._min_barge_in_frames = control.min_barge_in_frames
            if control.interruptible is not None and self._agent_session is not None:
                self._agent_session.set_turn_interruptible(control.interruptible)
            await self._send_json(
                {
                    "type": "vad_config_updated",
                    "protocol_version": 1,
                    "vad_updated": vad_updated,
                    "end_silence_ms": control.end_silence_ms,
                    "min_barge_in_frames": self._min_barge_in_frames,
                    "interruptible": (
                        self._agent_session.is_turn_interruptible
                        if self._agent_session is not None
                        else control.interruptible
                    ),
                    "dynamic_silence_enabled": ds_cfg is not None if control.update_dynamic_silence else None,
                }
            )
            return
        if isinstance(control, TextTurnMessage):
            if self._agent_session is None or self._session_llm is None:
                raise BrowserProtocolError(
                    "feature_unavailable", "text turns require an active LLM pipeline"
                )
            now_ns = monotonic_ns()
            await self._emit(
                TranscriptMessage(
                    utterance_id=next(self._text_turn_seq),
                    text=control.text,
                    is_final=True,
                    at_ms=0,
                )
            )
            await self._agent_session.start_turn(
                control.text,
                initial_milestones={
                    "speech_start": now_ns,
                    "speech_end": now_ns,
                    "asr_final": now_ns,
                },
            )
            return
        if self._agent_session is None:
            raise BrowserProtocolError(
                "feature_unavailable", "playback controls require an active LLM/TTS pipeline"
            )
        if isinstance(control, PlaybackStartedMessage):
            await self._agent_session.acknowledge_playback_started(control.turn_id, control.frame_id)
        elif isinstance(control, PlaybackAckMessage):
            await self._agent_session.acknowledge_played(control.turn_id, control.frame_id)
        else:
            raise BrowserProtocolError("unsupported_control", "unsupported control message")

    async def _handle_text_message(self, raw_data: str) -> None:
        try:
            payload = json.loads(raw_data)
            if not isinstance(payload, dict):
                raise BrowserProtocolError("invalid_message", "text message must be a JSON object")
            if not self._vad_session.started:
                hello = parse_hello_message(payload)
                if hello.persona is not None:
                    self._apply_persona(hello.persona)
                await self._emit(self._vad_session.start(hello))
                return
            await self._handle_control(parse_control_message(payload))
        except BrowserProtocolError as error:
            await self._reject_protocol(error)
        except json.JSONDecodeError:
            await self._reject_protocol(
                BrowserProtocolError("invalid_json", "text message must be valid JSON")
            )
        except PlaybackInvariantError as error:
            await self._reject_protocol(BrowserProtocolError("invalid_playback", str(error)))
        except ValueError as error:
            await self._reject_protocol(BrowserProtocolError("invalid_message", str(error)))
        except SessionProviderError as error:
            await self._reject_provider(error)

    async def _handle_binary_message(self, data: bytes) -> None:
        try:
            await self._send_responses(self._vad_session.push(data))
        except SessionProviderError as error:
            await self._reject_provider(error)
        except ValueError as error:
            await self._reject_protocol(
                BrowserProtocolError("invalid_audio_chunk", str(error)),
                close_code=1009,
            )

    async def run(self) -> None:
        """Run the WebSocket message loop and guarantee resource cleanup."""
        from aiohttp import WSMsgType

        try:
            async for message in self._socket:
                if message.type is WSMsgType.TEXT:
                    await self._handle_text_message(message.data)
                elif message.type is WSMsgType.BINARY:
                    await self._handle_binary_message(message.data)
                elif message.type is WSMsgType.ERROR:
                    break
        finally:
            self._frame_buffer.clear()
            await self._cancel_pending_flush(clear_buffer=True)
            await self._cancel_pre_translate()
            if self._agent_session is not None:
                session_id = self._agent_session.session_id
                await self._agent_session.close()
                if self._ctx.latency_logger is not None:
                    self._ctx.latency_logger.write_summary(session_id=session_id)
            if self._vad_session.started:
                with suppress(ValueError):
                    self._vad_session.finish()


async def handle_browser_websocket(request: Any, ctx: BrowserWsContext) -> Any:
    """Validate origin, upgrade to WebSocket, and run a BrowserWsSession."""
    from aiohttp import web

    if not is_valid_ws_origin(request.headers.get("Origin"), request.host):
        raise web.HTTPForbidden(text="WebSocket origin must match the diagnostics server")
    socket = web.WebSocketResponse(heartbeat=20, max_msg_size=MAX_WS_MESSAGE_BYTES)
    await socket.prepare(request)
    await BrowserWsSession(socket, ctx).run()
    return socket
