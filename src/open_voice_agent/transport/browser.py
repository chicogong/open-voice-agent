"""Local browser microphone transport and VAD diagnostics server."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator, Sequence
from contextlib import suppress
from copy import copy
from itertools import count
from pathlib import Path
from time import monotonic_ns
from typing import Any

from open_voice_agent import __version__
from open_voice_agent.asr.model import (
    AsyncStreamingAsrProvider,
    StreamingAsrFactoryAdapter,
    StreamingAsrProvider,
    ThreadedAsyncAsrAdapter,
)
from open_voice_agent.interpreter import SimultaneousTranslator
from open_voice_agent.knowledge import (
    HttpKnowledgeRetriever,
    KnowledgeRetriever,
    SqliteKnowledgeBase,
)
from open_voice_agent.llm import OllamaStreamingLlm, OpenAICompatibleLlm
from open_voice_agent.mcp import McpHttpToolBridge, McpServerConfig
from open_voice_agent.memory import MemoryStore, SqliteMemoryStore
from open_voice_agent.personas import DEFAULT_PERSONA_ID, VoicePersona, get_persona, list_personas
from open_voice_agent.protocol import (
    PROTOCOL_VERSION,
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
from open_voice_agent.runtime.events import SessionEvent
from open_voice_agent.runtime.playback import PlaybackInvariantError
from open_voice_agent.runtime.provider_lifecycle import ProviderBinding, ProviderLifecycleManager
from open_voice_agent.runtime.providers import (
    LLMProvider,
    ProviderStage,
    StreamingInputTTSProvider,
    ToolDefinition,
    TTSProvider,
)
from open_voice_agent.runtime.smart_turn import SmartTurnEngine
from open_voice_agent.runtime.turn_bridge import (
    TurnAction,
)
from open_voice_agent.transport.browser_security import (
    ALLOWED_BROWSER_ASSETS,
    BINARY_BROWSER_ASSETS,
    asset_headers,
    browser_asset_etag,
    is_valid_ws_origin,
)
from open_voice_agent.transport.browser_security import (
    browser_asset as _browser_asset,
)
from open_voice_agent.transport.browser_security import (
    browser_asset_bytes as _browser_asset_bytes,
)
from open_voice_agent.transport.browser_security import (
    security_headers as _security_headers,
)
from open_voice_agent.transport.browser_vad import (
    LEVEL_REPORT_FRAMES,
    MAX_AUDIO_CHUNK_BYTES,
    AsrFactory,
    BrowserOutput,
    BrowserVadSession,
    Clock,
    ModelFactory,
    SpeechEndAction,
    SpeechFrameAction,
    SpeechStartAction,
    TurnEngineFactory,
)
from open_voice_agent.transport.config import BrowserServerConfig
from open_voice_agent.vad import SileroVadOnnx, ensure_silero_model
from open_voice_agent.vad.frame import PcmFrame
from open_voice_agent.vad.model import VadProbabilityModel
from open_voice_agent.vision import (
    MAX_WS_MESSAGE_BYTES,
    LatestFrameBuffer,
    ScreenPoint,
    VisionFrame,
    build_screen_point_tool,
)

__all__ = [
    "LEVEL_REPORT_FRAMES",
    "MAX_AUDIO_CHUNK_BYTES",
    "AsrFactory",
    "BrowserOutput",
    "BrowserVadSession",
    "Clock",
    "ModelFactory",
    "SpeechEndAction",
    "SpeechFrameAction",
    "SpeechStartAction",
    "TurnEngineFactory",
    "_browser_asset",
    "_browser_asset_bytes",
    "_security_headers",
    "create_browser_app",
    "run_browser_server",
]


def create_browser_app(
    model_path: Path | None = None,
    asr_model_dir: Path | None = None,
    *,
    enable_asr: bool = False,
    model_factory: ModelFactory | None = None,
    asr_factory: AsrFactory | None = None,
    asr_provider: StreamingAsrProvider | AsyncStreamingAsrProvider | None = None,
    llm_provider: LLMProvider | None = None,
    tts_provider: TTSProvider | StreamingInputTTSProvider | None = None,
    turn_engine_factory: TurnEngineFactory | None = None,
    own_providers: bool = False,
    demo_mode: bool = False,
    knowledge: KnowledgeRetriever | None = None,
    memory: MemoryStore | None = None,
    tools: Sequence[ToolDefinition] = (),
    mcp_urls: Sequence[str] = (),
    turn_policy: TurnPolicy | None = None,
    vad_profile: str = "responsive",
    mode: str = "conversation",
    source_lang: str = "zh-CN",
    target_lang: str = "en-US",
) -> Any:
    """Create an aiohttp app without importing aiohttp in base installations."""
    try:
        from aiohttp import WSMsgType, web
    except ImportError as error:
        raise RuntimeError("install the 'browser' extra to run the browser demo") from error

    if tts_provider is not None and llm_provider is None:
        raise ValueError("TTS requires an LLM provider in the browser pipeline")

    resolved_asr_provider: StreamingAsrProvider | AsyncStreamingAsrProvider | None = asr_provider
    if resolved_asr_provider is None and asr_factory is not None:
        resolved_asr_provider = StreamingAsrFactoryAdapter(asr_factory)

    resolved_factory = model_factory
    if resolved_factory is None:
        verified_model = ensure_silero_model(model_path)

        def resolved_factory() -> VadProbabilityModel:
            return SileroVadOnnx(verified_model)

    if resolved_asr_provider is None and (enable_asr or asr_model_dir is not None):
        from open_voice_agent.asr.model_store import ensure_x_asr_model
        from open_voice_agent.asr.sherpa import SherpaOnnxRecognizer

        verified_asr_model = ensure_x_asr_model(asr_model_dir)
        asr_recognizer = SherpaOnnxRecognizer.from_model_dir(verified_asr_model)
        resolved_asr_provider = ThreadedAsyncAsrAdapter(asr_recognizer)

    provider_lifecycle = None
    if resolved_asr_provider is not None or llm_provider is not None:
        bindings = []
        if resolved_asr_provider is not None:
            bindings.append(
                ProviderBinding(ProviderStage.ASR, resolved_asr_provider, owned=own_providers)
            )
        if llm_provider is not None:
            bindings.append(ProviderBinding(ProviderStage.LLM, llm_provider, owned=own_providers))
        if tts_provider is not None:
            bindings.append(ProviderBinding(ProviderStage.TTS, tts_provider, owned=own_providers))
        provider_lifecycle = ProviderLifecycleManager(tuple(bindings))
    session_ids = count(1)
    active_tools: list[ToolDefinition] = list(tools)
    resolved_turn_policy = turn_policy or TurnPolicy()

    async def index(_: Any) -> Any:
        page = _browser_asset("index.html").replace(
            'data-demo-mode="false"',
            f'data-demo-mode="{str(demo_mode).lower()}"',
        )
        return web.Response(text=page, content_type="text/html", headers=_security_headers())

    async def asset(request: Any) -> Any:
        name = request.match_info["name"]
        if name not in ALLOWED_BROWSER_ASSETS:
            raise web.HTTPNotFound()
        headers = asset_headers(name)
        if request.headers.get("If-None-Match") == browser_asset_etag(name):
            return web.Response(status=304, headers=headers)
        if name in BINARY_BROWSER_ASSETS:
            return web.Response(
                body=_browser_asset_bytes(name),
                content_type=ALLOWED_BROWSER_ASSETS[name],
                headers=headers,
            )
        return web.Response(
            text=_browser_asset(name),
            content_type=ALLOWED_BROWSER_ASSETS[name],
            headers=headers,
        )

    async def health(_: Any) -> Any:
        payload: dict[str, object] = {
            "status": "ok",
            "version": __version__,
            "browser_protocol_version": PROTOCOL_VERSION,
        }
        if demo_mode:
            payload["mode"] = "mock"
        if knowledge is not None:
            payload["knowledge"] = True
        if memory is not None:
            payload["memory"] = True
        if active_tools:
            payload["tools"] = [t.name for t in active_tools]
        if vad_profile != "responsive":
            payload["vad_profile"] = vad_profile
        if mode == "interpreter":
            payload["session_mode"] = mode
            payload["source_lang"] = source_lang
            payload["target_lang"] = target_lang
        return web.json_response(payload)

    async def personas(_: Any) -> Any:
        return web.json_response(
            {
                "default": DEFAULT_PERSONA_ID,
                "personas": [persona.as_public_dict() for persona in list_personas()],
            }
        )

    async def websocket(request: Any) -> Any:
        if not is_valid_ws_origin(request.headers.get("Origin"), request.host):
            raise web.HTTPForbidden(text="WebSocket origin must match the diagnostics server")
        socket = web.WebSocketResponse(heartbeat=20, max_msg_size=MAX_WS_MESSAGE_BYTES)
        await socket.prepare(request)
        # Keep persona and screen-vision buffers isolated per socket. Share the
        # underlying inference engines and their application-owned lifecycle.
        frame_buffer = LatestFrameBuffer(max_frames=4, max_age_ms=30_000)
        session_llm = copy(llm_provider) if hasattr(llm_provider, "system_prompt") else llm_provider
        vision_attached = isinstance(session_llm, OpenAICompatibleLlm)
        if isinstance(session_llm, OpenAICompatibleLlm):
            session_llm.set_image_supplier(lambda: frame_buffer.latest(2))
        session_tts = (
            copy(tts_provider)
            if hasattr(tts_provider, "speaker_id") or hasattr(tts_provider, "speed")
            else tts_provider
        )
        session = BrowserVadSession(
            resolved_factory,
            asr_enabled=resolved_asr_provider is not None,
            llm_enabled=session_llm is not None,
            tts_enabled=session_tts is not None,
            knowledge_enabled=knowledge is not None,
            memory_enabled=memory is not None,
            tool_names=tuple(t.name for t in active_tools),
            vad_profile=vad_profile,
            mode=mode,
        )
        active_mode = mode
        translator = (
            SimultaneousTranslator(session_llm, source_lang=source_lang, target_lang=target_lang)
            if session_llm is not None
            else None
        )
        pre_translate_task: asyncio.Task[None] | None = None
        send_lock = asyncio.Lock()
        speech_start_ns: int | None = None
        speech_end_ns: int | None = None

        async def emit(message: BrowserServerMessage) -> None:
            async with send_lock:
                if not socket.closed:
                    await socket.send_json(message.as_dict())

        async def emit_session(event: SessionEvent) -> None:
            message = session_event_to_browser_message(event)
            if message is not None:
                await emit(message)

        async def emit_audio(frame: AudioFrame) -> None:
            await emit(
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

        async def reject_protocol(error: BrowserProtocolError, *, close_code: int = 1003) -> None:
            await emit(
                ErrorMessage(
                    code=error.code,
                    message=str(error),
                    supported_versions=error.supported_versions,
                )
            )
            await socket.close(code=close_code, message=b"invalid protocol message")

        async def reject_provider(error: SessionProviderError) -> None:
            await emit(ErrorMessage(stage=error.stage.value, message=str(error)))
            await socket.close(code=1011, message=b"provider failure")

        text_turn_seq = count(1)

        async def emit_screen_highlight(point: ScreenPoint) -> None:
            async with send_lock:
                if not socket.closed:
                    await socket.send_json(
                        {
                            "type": "screen_highlight",
                            "x": point.x,
                            "y": point.y,
                            "label": point.label,
                        }
                    )

        socket_tools = list(active_tools)
        if vision_attached and not any(t.name == "highlight_screen_element" for t in socket_tools):
            socket_tools.append(build_screen_point_tool(emit_screen_highlight))

        agent_session = (
            AgentSession.from_config(
                AgentSessionConfig(
                    session_id=f"browser-{next(session_ids)}",
                    # This direct user-facing transport already exposes these
                    # values in WebSocket v1 and opts in explicitly.
                    event_privacy=SessionEventPrivacy(
                        include_played_text=True,
                        include_provider_error_message=True,
                    ),
                    turn_policy=resolved_turn_policy,
                ),
                AgentProviders(
                    asr=resolved_asr_provider,
                    llm=session_llm,
                    tts=session_tts,
                ),
                emit=emit_session,
                emit_audio=emit_audio if session_tts is not None else None,
                provider_lifecycle=provider_lifecycle,
                round_id_factory=lambda turn_id: f"browser-turn-{turn_id}",
                turn_engine=turn_engine_factory() if turn_engine_factory is not None else None,
                tools=tuple(socket_tools),
                knowledge=knowledge,
                memory=memory,
            )
            if resolved_asr_provider is not None or session_llm is not None
            else None
        )
        deferred_barge_in_frames: list[PcmFrame] | None = None

        async def cancel_pre_translate() -> None:
            nonlocal pre_translate_task
            if pre_translate_task is not None and not pre_translate_task.done():
                pre_translate_task.cancel()
                with suppress(BaseException):
                    await pre_translate_task
            pre_translate_task = None

        async def emit_transcript(
            transcript: SessionTranscript,
            *,
            at_ms: int,
            observed_ns: int,
        ) -> None:
            nonlocal speech_start_ns, speech_end_ns, pre_translate_task
            await emit(
                TranscriptMessage(
                    utterance_id=transcript.utterance_id,
                    text=transcript.text,
                    is_final=transcript.is_final,
                    at_ms=at_ms,
                )
            )
            if active_mode == "interpreter" and translator is not None and transcript.text.strip():
                if not transcript.is_final:
                    await cancel_pre_translate()

                    async def _run_pre() -> None:
                        upd = await translator.pre_translate(transcript.text)
                        if upd is not None:
                            await emit(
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

                    pre_translate_task = asyncio.create_task(_run_pre())
                    return
                await cancel_pre_translate()
                committed = await translator.commit_and_translate(transcript.text, force_final=True)
                for upd in committed:
                    await emit(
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
                    if session_tts is not None and upd.translated_text.strip():
                        round_id = f"browser-turn-{transcript.utterance_id}"
                        if isinstance(session_tts, StreamingInputTTSProvider):
                            tts_stream = await session_tts.open_stream(round_id=round_id)
                            try:
                                await tts_stream.send_text(upd.translated_text)
                                await tts_stream.flush()
                                async for frame in tts_stream.frames():
                                    await emit_audio(frame)
                            finally:
                                await tts_stream.aclose()
                        else:
                            async for frame in session_tts.synthesize(upd.translated_text, round_id=round_id):
                                await emit_audio(frame)
                speech_start_ns = None
                speech_end_ns = None
                return
            if (
                agent_session is not None
                and session_llm is not None
                and transcript.is_final
                and transcript.text.strip()
            ):
                initial = {
                    "speech_start": speech_start_ns or observed_ns,
                    "speech_end": speech_end_ns or observed_ns,
                    "asr_final": observed_ns,
                }
                await agent_session.start_turn(
                    transcript.text,
                    initial_milestones=initial,
                )
                speech_start_ns = None
                speech_end_ns = None

        async def send_responses(responses: list[BrowserOutput]) -> None:
            nonlocal speech_start_ns, speech_end_ns, deferred_barge_in_frames
            for response in responses:
                if isinstance(response, SpeechStartAction):
                    speech_start_ns = response.observed_ns
                    speech_end_ns = None
                    if agent_session is not None:
                        if turn_engine_factory is not None and agent_session.is_assistant_speaking:
                            snr_db = response.message.energy_dbfs - response.message.noise_floor_dbfs
                            echo_likely = response.message.probability < 0.72 or snr_db < 14.0
                            directive = await agent_session.evaluate_turn(
                                now_ms=response.at_ms,
                                speech_active=True,
                                echo_likely=echo_likely,
                            )
                            if directive.action is not TurnAction.INTERRUPT:
                                deferred_barge_in_frames = list(response.pre_roll)
                                await emit(response.message)
                                continue
                        deferred_barge_in_frames = None
                        result = await agent_session.start_utterance(response.pre_roll)
                        # Preserve v1 cancellation-before-speech-start wire order.
                        # Provider cancellation has already completed; this is
                        # only a transport delivery barrier.
                        await agent_session.wait_event_sink_idle()
                        await emit(response.message)
                        for transcript_update in result.transcripts:
                            await emit_transcript(
                                transcript_update,
                                at_ms=response.at_ms,
                                observed_ns=response.observed_ns,
                            )
                    else:
                        await emit(response.message)
                    continue
                if isinstance(response, SpeechFrameAction):
                    if agent_session is not None:
                        if deferred_barge_in_frames is not None:
                            deferred_barge_in_frames.append(response.frame)
                            if agent_session.is_assistant_speaking:
                                directive = await agent_session.evaluate_turn(
                                    now_ms=response.at_ms,
                                    speech_active=True,
                                )
                                if directive.action is not TurnAction.INTERRUPT:
                                    continue
                            buffered = tuple(deferred_barge_in_frames)
                            deferred_barge_in_frames = None
                            result = await agent_session.start_utterance(buffered)
                            for transcript_update in result.transcripts:
                                await emit_transcript(
                                    transcript_update,
                                    at_ms=response.at_ms,
                                    observed_ns=response.observed_ns,
                                )
                            continue
                        frame_update = await agent_session.accept_audio_async(response.frame)
                        if frame_update is not None:
                            await emit_transcript(
                                frame_update,
                                at_ms=response.at_ms,
                                observed_ns=response.observed_ns,
                            )
                    continue
                if isinstance(response, SpeechEndAction):
                    speech_end_ns = response.observed_ns
                    if response.message is not None:
                        await emit(response.message)
                    if agent_session is not None:
                        if deferred_barge_in_frames is not None:
                            await agent_session.evaluate_turn(
                                now_ms=response.at_ms,
                                speech_active=False,
                            )
                            deferred_barge_in_frames = None
                            continue
                        if response.frame is not None:
                            frame_update = await agent_session.accept_audio_async(response.frame)
                            if frame_update is not None:
                                await emit_transcript(
                                    frame_update,
                                    at_ms=response.at_ms,
                                    observed_ns=response.observed_ns,
                                )
                        final_update = await agent_session.finish_utterance_async()
                        if final_update is not None:
                            if turn_engine_factory is not None and final_update.text.strip():
                                await agent_session.evaluate_turn(
                                    now_ms=response.at_ms + 600,
                                    speech_active=False,
                                    transcript=final_update.text,
                                    is_final=True,
                                )
                            await emit_transcript(
                                final_update,
                                at_ms=response.at_ms,
                                observed_ns=monotonic_ns(),
                            )
                    continue
                await emit(response)

        def apply_persona(persona_id: str, *, clear_history: bool = False) -> VoicePersona:
            persona = get_persona(persona_id)
            if session_llm is not None and hasattr(session_llm, "system_prompt"):
                session_llm.system_prompt = persona.system_prompt
            if session_tts is not None:
                if hasattr(session_tts, "speaker_id"):
                    max_speakers = getattr(session_tts, "num_speakers", None)
                    if max_speakers is None or persona.tts_speaker < max_speakers:
                        session_tts.speaker_id = persona.tts_speaker
                if hasattr(session_tts, "speed"):
                    session_tts.speed = persona.tts_speed
            if clear_history and agent_session is not None:
                agent_session.clear_history()
            return persona

        try:
            async for message in socket:
                if message.type is WSMsgType.TEXT:
                    try:
                        payload = json.loads(message.data)
                        if not isinstance(payload, dict):
                            raise BrowserProtocolError("invalid_message", "text message must be a JSON object")
                        if not session.started:
                            hello = parse_hello_message(payload)
                            if hello.persona is not None:
                                apply_persona(hello.persona)
                            await emit(session.start(hello))
                            continue

                        control = parse_control_message(payload)
                        if isinstance(control, StopMessage):
                            await send_responses(session.finish())
                            await socket.close(code=1000, message=b"stream complete")
                        elif isinstance(control, SetPersonaMessage):
                            updated = apply_persona(control.persona, clear_history=True)
                            async with send_lock:
                                if not socket.closed:
                                    await socket.send_json(
                                        {"type": "persona_updated", "persona": updated.as_public_dict()}
                                    )
                        elif isinstance(control, SetModeMessage):
                            active_mode = control.mode
                            if translator is not None:
                                translator.configure(
                                    source_lang=control.source_lang,
                                    target_lang=control.target_lang,
                                )
                            async with send_lock:
                                if not socket.closed:
                                    await socket.send_json(
                                        {
                                            "type": "mode_updated",
                                            "mode": active_mode,
                                            "source_lang": translator.source_lang if translator else source_lang,
                                            "target_lang": translator.target_lang if translator else target_lang,
                                        }
                                    )
                        elif isinstance(control, InterruptMessage):
                            await cancel_pre_translate()
                            if agent_session is not None:
                                await agent_session.interrupt(reason="manual_interrupt")
                        elif isinstance(control, VideoFrameMessage):
                            frame_buffer.push(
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
                            async with send_lock:
                                if not socket.closed:
                                    await socket.send_json(
                                        {
                                            "type": "vision_status",
                                            **frame_buffer.status(attached_to_llm=vision_attached),
                                        }
                                    )
                        elif isinstance(control, ClearVisionMessage):
                            frame_buffer.clear()
                            async with send_lock:
                                if not socket.closed:
                                    await socket.send_json(
                                        {
                                            "type": "vision_status",
                                            **frame_buffer.status(attached_to_llm=vision_attached),
                                        }
                                    )
                        elif isinstance(control, SetVisionDetailMessage):
                            if isinstance(session_llm, OpenAICompatibleLlm):
                                session_llm.vision_detail = control.detail
                            async with send_lock:
                                if not socket.closed:
                                    await socket.send_json(
                                        {
                                            "type": "vision_status",
                                            **frame_buffer.status(attached_to_llm=vision_attached),
                                            "vision_detail": control.detail,
                                        }
                                    )
                        elif isinstance(control, TextTurnMessage):
                            if agent_session is None or session_llm is None:
                                raise BrowserProtocolError(
                                    "feature_unavailable", "text turns require an active LLM pipeline"
                                )
                            now_ns = monotonic_ns()
                            await emit(
                                TranscriptMessage(
                                    utterance_id=next(text_turn_seq),
                                    text=control.text,
                                    is_final=True,
                                    at_ms=0,
                                )
                            )
                            await agent_session.start_turn(
                                control.text,
                                initial_milestones={
                                    "speech_start": now_ns,
                                    "speech_end": now_ns,
                                    "asr_final": now_ns,
                                },
                            )
                        elif agent_session is None:
                            raise BrowserProtocolError(
                                "feature_unavailable", "playback controls require an active LLM/TTS pipeline"
                            )
                        elif isinstance(control, PlaybackStartedMessage):
                            await agent_session.acknowledge_playback_started(
                                control.turn_id, control.frame_id
                            )
                        elif isinstance(control, PlaybackAckMessage):
                            await agent_session.acknowledge_played(control.turn_id, control.frame_id)
                        else:
                            raise BrowserProtocolError("unsupported_control", "unsupported control message")
                    except BrowserProtocolError as error:
                        await reject_protocol(error)
                    except json.JSONDecodeError:
                        await reject_protocol(BrowserProtocolError("invalid_json", "text message must be valid JSON"))
                    except PlaybackInvariantError as error:
                        await reject_protocol(BrowserProtocolError("invalid_playback", str(error)))
                    except ValueError as error:
                        await reject_protocol(BrowserProtocolError("invalid_message", str(error)))
                    except SessionProviderError as error:
                        await reject_provider(error)
                elif message.type is WSMsgType.BINARY:
                    try:
                        await send_responses(session.push(message.data))
                    except SessionProviderError as error:
                        await reject_provider(error)
                    except ValueError as error:
                        await reject_protocol(
                            BrowserProtocolError("invalid_audio_chunk", str(error)),
                            close_code=1009,
                        )
                elif message.type is WSMsgType.ERROR:
                    break
        finally:
            frame_buffer.clear()
            await cancel_pre_translate()
            if agent_session is not None:
                await agent_session.close()
            if session.started:
                with suppress(ValueError):
                    session.finish()
        return socket

    app = web.Application(client_max_size=MAX_WS_MESSAGE_BYTES)
    if provider_lifecycle is not None:

        async def provider_lifecycle_context(_: Any) -> AsyncIterator[None]:
            await provider_lifecycle.warmup()
            yield
            await provider_lifecycle.aclose()

        app.cleanup_ctx.append(provider_lifecycle_context)
    if mcp_urls or knowledge is not None or memory is not None:

        async def _discover_mcp_tools(mcp_url: str) -> None:
            with suppress(Exception):
                bridge = McpHttpToolBridge(McpServerConfig(url=mcp_url))
                discovered = await bridge.discover_tools()
                existing_names = {t.name for t in active_tools}
                for tool in discovered:
                    if tool.name not in existing_names:
                        active_tools.append(tool)
                        existing_names.add(tool.name)

        async def agent_extensions_context(_: Any) -> AsyncIterator[None]:
            for mcp_url in mcp_urls:
                await _discover_mcp_tools(mcp_url)
            yield
            if own_providers:
                if knowledge is not None and hasattr(knowledge, "aclose"):
                    await knowledge.aclose()
                if memory is not None and hasattr(memory, "aclose"):
                    await memory.aclose()

        app.cleanup_ctx.append(agent_extensions_context)
    app.router.add_get("/", index)
    app.router.add_get("/assets/{name}", asset)
    app.router.add_get("/health", health)
    app.router.add_get("/api/personas", personas)
    app.router.add_get("/ws/vad", websocket)
    return app


def run_browser_server(config: BrowserServerConfig) -> None:
    """Run the local diagnostics server until interrupted."""
    try:
        from aiohttp import web
    except ImportError as error:
        raise RuntimeError("install the 'browser' extra to run the browser demo") from error
    model_factory: ModelFactory | None = None
    asr_factory: AsrFactory | None = None
    asr_provider: StreamingAsrProvider | AsyncStreamingAsrProvider | None = None
    llm_provider: LLMProvider | None = None
    tts_provider: TTSProvider | StreamingInputTTSProvider | None = None
    if config.demo_mode:
        from open_voice_agent.demo import (
            DemoEnergyVad,
            DemoLlmProvider,
            DemoStreamingAsr,
            DemoTtsProvider,
        )

        model_factory = DemoEnergyVad
        asr_factory = DemoStreamingAsr
        llm_provider = DemoLlmProvider()
        tts_provider = DemoTtsProvider()
    else:
        if config.enable_asr and config.asr_provider == "streaming":
            from typing import cast

            from open_voice_agent.asr import (
                StreamingAsrConfig,
                StreamingAsrProtocol,
                WebSocketStreamingAsrProvider,
            )

            assert config.asr_url is not None
            asr_provider = WebSocketStreamingAsrProvider(
                StreamingAsrConfig(
                    url=config.asr_url,
                    protocol=cast(StreamingAsrProtocol, config.asr_protocol),
                    model=config.asr_model,
                    language=config.asr_language,
                    api_key=config.asr_api_key,
                )
            )
        if config.enable_llm:
            if config.llm_provider == "openai":
                llm_provider = OpenAICompatibleLlm.from_env(
                    model=config.llm_model,
                    base_url=config.llm_base_url,
                    api_key=config.llm_api_key,
                )
            else:
                llm_provider = OllamaStreamingLlm(base_url=config.ollama_url, model=config.llm_model)
    if config.enable_tts and not config.demo_mode:
        if llm_provider is None:
            raise ValueError("--tts requires --llm")
        if config.tts_provider == "streaming":
            from typing import cast

            from open_voice_agent.tts import (
                StreamingInputTTSConfig,
                StreamingTtsProtocol,
                WebSocketStreamingTTSProvider,
            )

            assert config.tts_url is not None
            tts_provider = WebSocketStreamingTTSProvider(
                StreamingInputTTSConfig(
                    url=config.tts_url,
                    protocol=cast(StreamingTtsProtocol, config.tts_protocol),
                    sample_rate=config.tts_sample_rate,
                    api_key=config.tts_api_key,
                    voice=config.tts_voice,
                    model=config.tts_model,
                )
            )
        else:
            from open_voice_agent.tts import KokoroStreamingTts, ensure_kokoro_model

            verified_tts_model = ensure_kokoro_model(config.tts_model_dir)
            tts_provider = KokoroStreamingTts.from_model_dir(
                verified_tts_model,
                speaker_id=config.tts_speaker,
                speed=config.tts_speed,
            )
    knowledge: KnowledgeRetriever | None = None
    if config.kb_dir is not None:
        kb = SqliteKnowledgeBase(":memory:")
        kb.add_directory(config.kb_dir)
        knowledge = kb
    elif config.kb_url is not None:
        knowledge = HttpKnowledgeRetriever(config.kb_url, api_key=config.kb_api_key)
    memory: MemoryStore | None = SqliteMemoryStore(config.memory_db) if config.memory_db is not None else None
    turn_policy = TurnPolicy(
        tool_timeout_s=config.tool_timeout_s,
        tool_filler_delay_s=config.tool_filler_delay_s,
        tool_filler_text=config.tool_filler_text,
    )
    web.run_app(
        create_browser_app(
            config.model_path,
            config.asr_model_dir,
            enable_asr=config.enable_asr and not config.demo_mode and asr_provider is None,
            model_factory=model_factory,
            asr_factory=asr_factory,
            asr_provider=asr_provider,
            llm_provider=llm_provider,
            tts_provider=tts_provider,
            turn_engine_factory=SmartTurnEngine if config.smart_turn else None,
            own_providers=True,
            demo_mode=config.demo_mode,
            knowledge=knowledge,
            memory=memory,
            mcp_urls=config.mcp_urls,
            turn_policy=turn_policy,
            vad_profile=config.vad_profile,
            mode=config.mode,
            source_lang=config.source_lang,
            target_lang=config.target_lang,
        ),
        host=config.host,
        port=config.port,
        print=None,
    )
