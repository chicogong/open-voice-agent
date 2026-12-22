"""Local browser microphone transport and VAD diagnostics server."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator, Callable
from copy import copy
from dataclasses import dataclass
from importlib.resources import files
from itertools import count
from pathlib import Path
from time import monotonic_ns
from typing import Any
from urllib.parse import urlsplit

from open_voice_agent import __version__
from open_voice_agent.asr.model import (
    AsyncStreamingAsrProvider,
    StreamingAsr,
    StreamingAsrFactoryAdapter,
    StreamingAsrProvider,
    ThreadedAsyncAsrAdapter,
)
from open_voice_agent.audio import PcmInputFormat, StreamingPcmNormalizer
from open_voice_agent.llm import OllamaStreamingLlm, OpenAICompatibleLlm
from open_voice_agent.personas import DEFAULT_PERSONA_ID, VoicePersona, get_persona, list_personas
from open_voice_agent.protocol import (
    PROTOCOL_VERSION,
    AudioFrameMessage,
    BrowserProtocolError,
    BrowserServerMessage,
    ErrorMessage,
    FeatureStatus,
    HelloMessage,
    LevelMessage,
    PcmFormat,
    PlaybackAckMessage,
    PlaybackStartedMessage,
    ReadyMessage,
    ServerMessage,
    SetPersonaMessage,
    StopMessage,
    StoppedMessage,
    TranscriptMessage,
    VadEventMessage,
    VadFormat,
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
)
from open_voice_agent.runtime.events import SessionEvent
from open_voice_agent.runtime.playback import PlaybackInvariantError
from open_voice_agent.runtime.provider_lifecycle import ProviderBinding, ProviderLifecycleManager
from open_voice_agent.runtime.providers import (
    LLMProvider,
    ProviderStage,
    StreamingInputTTSProvider,
    TTSProvider,
)
from open_voice_agent.runtime.turn_bridge import (
    LocalRuleTurnEngine,
    TurnAction,
    TurnDecisionEngine,
)
from open_voice_agent.transport.config import BrowserServerConfig
from open_voice_agent.vad import SileroVadOnnx, VadProcessor, ensure_silero_model
from open_voice_agent.vad.frame import PcmFrame
from open_voice_agent.vad.model import VadProbabilityModel
from open_voice_agent.vad.policy import VadEvent, VadEventType

MAX_AUDIO_CHUNK_BYTES = 256 * 1024
LEVEL_REPORT_FRAMES = 5

ModelFactory = Callable[[], VadProbabilityModel]
AsrFactory = Callable[[], StreamingAsr]
TurnEngineFactory = Callable[[], TurnDecisionEngine]
Clock = Callable[[], int]


@dataclass(frozen=True, slots=True)
class SpeechStartAction:
    message: VadEventMessage
    pre_roll: tuple[PcmFrame, ...]
    at_ms: int
    observed_ns: int


@dataclass(frozen=True, slots=True)
class SpeechFrameAction:
    frame: PcmFrame
    at_ms: int
    observed_ns: int


@dataclass(frozen=True, slots=True)
class SpeechEndAction:
    message: VadEventMessage | None
    frame: PcmFrame | None
    at_ms: int
    observed_ns: int


BrowserOutput = ServerMessage | SpeechStartAction | SpeechFrameAction | SpeechEndAction


class BrowserVadSession:
    """Own normalization and recurrent VAD state for one browser connection."""

    def __init__(
        self,
        model_factory: ModelFactory,
        *,
        asr_enabled: bool = False,
        llm_enabled: bool = False,
        tts_enabled: bool = False,
        clock: Clock = monotonic_ns,
    ) -> None:
        self._model_factory = model_factory
        self._asr_enabled = asr_enabled
        self._llm_enabled = llm_enabled
        self._tts_enabled = tts_enabled
        self._clock = clock
        self._normalizer: StreamingPcmNormalizer | None = None
        self._processor: VadProcessor | None = None
        self._speech_active = False
        self._processed_frames = 0
        self._last_reported_frame = 0
        self._peak_probability = 0.0
        self._ended = False

    @property
    def started(self) -> bool:
        return self._normalizer is not None

    def start(self, message: HelloMessage) -> ReadyMessage:
        if self.started:
            raise ValueError("audio stream is already initialized")
        input_format = PcmInputFormat(message.sample_rate, message.channels, message.sample_width)
        self._normalizer = StreamingPcmNormalizer(input_format)
        self._processor = VadProcessor(self._model_factory())
        return ReadyMessage(
            input=PcmFormat(message.sample_rate, message.channels, message.sample_width),
            vad=VadFormat(sample_rate=16_000, channels=1, frame_samples=512, frame_ms=32),
            asr=FeatureStatus(self._asr_enabled),
            llm=FeatureStatus(self._llm_enabled),
            tts=FeatureStatus(self._tts_enabled),
        )

    def push(self, data: bytes) -> list[BrowserOutput]:
        if not self.started or self._normalizer is None:
            raise ValueError("audio stream is not initialized")
        if self._ended:
            raise ValueError("audio stream has ended")
        if not data:
            return []
        if len(data) > MAX_AUDIO_CHUNK_BYTES:
            raise ValueError(f"audio chunk exceeds {MAX_AUDIO_CHUNK_BYTES} bytes")
        return self._process_frames(self._normalizer.push(data))

    def finish(self) -> list[BrowserOutput]:
        if not self.started or self._normalizer is None:
            raise ValueError("audio stream is not initialized")
        if self._ended:
            return []
        self._ended = True
        messages = self._process_frames(self._normalizer.flush(pad=True))
        if self._speech_active:
            messages.append(
                SpeechEndAction(
                    message=None,
                    frame=None,
                    at_ms=self._processed_frames * 32,
                    observed_ns=self._clock(),
                )
            )
            self._speech_active = False
        messages.append(
            StoppedMessage(
                processed_frames=self._processed_frames,
                audio_duration_ms=self._processed_frames * 32,
                peak_probability=round(self._peak_probability, 6),
            )
        )
        return messages

    def _process_frames(self, frames: tuple[PcmFrame, ...]) -> list[BrowserOutput]:
        if self._processor is None:
            raise ValueError("audio stream is not initialized")
        messages: list[BrowserOutput] = []
        latest_probability = 0.0
        latest_energy = -120.0
        for frame in frames:
            probability, event = self._processor.process(frame)
            latest_probability = probability
            latest_energy = frame.rms_dbfs
            self._peak_probability = max(self._peak_probability, probability)
            self._processed_frames += 1
            observed_ns = self._clock()
            at_ms = self._processed_frames * 32
            if event is not None and event.type is VadEventType.SPEECH_START:
                self._speech_active = True
                messages.append(
                    SpeechStartAction(
                        message=self._vad_message(event),
                        pre_roll=event.pre_roll,
                        at_ms=at_ms,
                        observed_ns=observed_ns,
                    )
                )
            elif event is not None and event.type is VadEventType.SPEECH_END:
                messages.append(
                    SpeechEndAction(
                        message=self._vad_message(event),
                        frame=frame if self._speech_active else None,
                        at_ms=at_ms,
                        observed_ns=observed_ns,
                    )
                )
                self._speech_active = False
            elif self._speech_active:
                messages.append(SpeechFrameAction(frame, at_ms, observed_ns))
            elif event is not None:
                messages.append(self._vad_message(event))

        if self._processed_frames - self._last_reported_frame >= LEVEL_REPORT_FRAMES:
            self._last_reported_frame = self._processed_frames
            messages.append(
                LevelMessage(
                    processed_frames=self._processed_frames,
                    audio_duration_ms=self._processed_frames * 32,
                    probability=round(latest_probability, 6),
                    peak_probability=round(self._peak_probability, 6),
                    energy_dbfs=round(latest_energy, 2),
                    state=self._processor.policy.state.value,
                )
            )
        return messages

    def _vad_message(self, event: VadEvent) -> VadEventMessage:
        return VadEventMessage(
            event=event.type.value,
            at_ms=event.frame_sequence * 32,
            probability=round(event.probability, 6),
            energy_dbfs=round(event.energy_dbfs, 2),
            noise_floor_dbfs=round(event.noise_floor_dbfs, 2),
            speech_duration_ms=event.speech_duration_ms,
        )

def _browser_asset(name: str) -> str:
    return files("open_voice_agent.browser").joinpath(name).read_text(encoding="utf-8")


def _browser_asset_bytes(name: str) -> bytes:
    return files("open_voice_agent.browser").joinpath(name).read_bytes()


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

    async def index(_: Any) -> Any:
        page = _browser_asset("index.html").replace(
            'data-demo-mode="false"',
            f'data-demo-mode="{str(demo_mode).lower()}"',
        )
        return web.Response(text=page, content_type="text/html", headers=_security_headers())

    async def asset(request: Any) -> Any:
        name = request.match_info["name"]
        allowed = {
            "app.js": "application/javascript",
            "audio-worklet.js": "application/javascript",
            "styles.css": "text/css",
            "favicon.svg": "image/svg+xml",
            "sample-question.wav": "audio/wav",
        }
        if name not in allowed:
            raise web.HTTPNotFound()
        if name == "sample-question.wav":
            return web.Response(
                body=_browser_asset_bytes(name),
                content_type=allowed[name],
                headers=_security_headers(),
            )
        return web.Response(text=_browser_asset(name), content_type=allowed[name], headers=_security_headers())

    async def health(_: Any) -> Any:
        payload: dict[str, object] = {
            "status": "ok",
            "version": __version__,
            "browser_protocol_version": PROTOCOL_VERSION,
        }
        if demo_mode:
            payload["mode"] = "mock"
        return web.json_response(payload)

    async def personas(_: Any) -> Any:
        return web.json_response(
            {
                "default": DEFAULT_PERSONA_ID,
                "personas": [persona.as_public_dict() for persona in list_personas()],
            }
        )

    async def websocket(request: Any) -> Any:
        origin = request.headers.get("Origin")
        if origin is not None and urlsplit(origin).netloc.lower() != request.host.lower():
            raise web.HTTPForbidden(text="WebSocket origin must match the diagnostics server")
        socket = web.WebSocketResponse(heartbeat=20, max_msg_size=MAX_AUDIO_CHUNK_BYTES)
        await socket.prepare(request)
        # Keep persona settings local to this socket. Share the underlying
        # inference engines and their application-owned lifecycle.
        session_llm = copy(llm_provider) if hasattr(llm_provider, "system_prompt") else llm_provider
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
        )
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
            )
            if resolved_asr_provider is not None or session_llm is not None
            else None
        )
        deferred_barge_in_frames: list[PcmFrame] | None = None

        async def emit_transcript(
            transcript: SessionTranscript,
            *,
            at_ms: int,
            observed_ns: int,
        ) -> None:
            nonlocal speech_start_ns, speech_end_ns
            await emit(
                TranscriptMessage(
                    utterance_id=transcript.utterance_id,
                    text=transcript.text,
                    is_final=transcript.is_final,
                    at_ms=at_ms,
                )
            )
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
                            directive = await agent_session.evaluate_turn(
                                now_ms=response.at_ms,
                                speech_active=True,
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
            if agent_session is not None:
                await agent_session.close()
            if session.started:
                try:
                    session.finish()
                except ValueError:
                    pass
        return socket

    app = web.Application(client_max_size=MAX_AUDIO_CHUNK_BYTES)
    if provider_lifecycle is not None:

        async def provider_lifecycle_context(_: Any) -> AsyncIterator[None]:
            await provider_lifecycle.warmup()
            yield
            await provider_lifecycle.aclose()

        app.cleanup_ctx.append(provider_lifecycle_context)
    app.router.add_get("/", index)
    app.router.add_get("/assets/{name}", asset)
    app.router.add_get("/health", health)
    app.router.add_get("/api/personas", personas)
    app.router.add_get("/ws/vad", websocket)
    return app


def _security_headers() -> dict[str, str]:
    return {
        "Content-Security-Policy": (
            "default-src 'self'; connect-src 'self' ws: wss:; media-src 'self' blob:; style-src 'self'"
        ),
        "Referrer-Policy": "no-referrer",
        "X-Content-Type-Options": "nosniff",
    }


def run_browser_server(config: BrowserServerConfig) -> None:
    """Run the local diagnostics server until interrupted."""
    try:
        from aiohttp import web
    except ImportError as error:
        raise RuntimeError("install the 'browser' extra to run the browser demo") from error
    model_factory: ModelFactory | None = None
    asr_factory: AsrFactory | None = None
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
    elif config.enable_llm:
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
    web.run_app(
        create_browser_app(
            config.model_path,
            config.asr_model_dir,
            enable_asr=config.enable_asr and not config.demo_mode,
            model_factory=model_factory,
            asr_factory=asr_factory,
            llm_provider=llm_provider,
            tts_provider=tts_provider,
            turn_engine_factory=LocalRuleTurnEngine if config.smart_turn else None,
            own_providers=True,
            demo_mode=config.demo_mode,
        ),
        host=config.host,
        port=config.port,
        print=None,
    )
