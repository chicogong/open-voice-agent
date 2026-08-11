"""Local browser microphone transport and VAD diagnostics server."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator, Callable
from importlib.resources import files
from itertools import count
from pathlib import Path
from time import monotonic_ns
from typing import Any
from urllib.parse import urlsplit

from open_voice_agent import __version__
from open_voice_agent.asr.model import StreamingAsr, TranscriptUpdate
from open_voice_agent.audio import PcmInputFormat, StreamingPcmNormalizer
from open_voice_agent.llm import OllamaStreamingLlm
from open_voice_agent.protocol import (
    PROTOCOL_VERSION,
    BrowserProtocolError,
    HelloMessage,
    PlaybackAckMessage,
    PlaybackStartedMessage,
    StopMessage,
    parse_control_message,
    parse_hello_message,
)
from open_voice_agent.runtime.agent_session import AgentSession
from open_voice_agent.runtime.audio import AudioFrame
from open_voice_agent.runtime.playback import PlaybackInvariantError
from open_voice_agent.runtime.provider_lifecycle import ProviderBinding, ProviderLifecycleManager
from open_voice_agent.runtime.providers import LLMProvider, ProviderStage, TTSProvider
from open_voice_agent.vad import SileroVadOnnx, VadProcessor, ensure_silero_model
from open_voice_agent.vad.frame import PcmFrame
from open_voice_agent.vad.model import VadProbabilityModel
from open_voice_agent.vad.policy import VadEvent, VadEventType

MAX_AUDIO_CHUNK_BYTES = 256 * 1024
LEVEL_REPORT_FRAMES = 5

ModelFactory = Callable[[], VadProbabilityModel]
AsrFactory = Callable[[], StreamingAsr]
Clock = Callable[[], int]


class BrowserVadSession:
    """Own normalization and recurrent VAD state for one browser connection."""

    def __init__(
        self,
        model_factory: ModelFactory,
        asr_factory: AsrFactory | None = None,
        *,
        llm_enabled: bool = False,
        tts_enabled: bool = False,
        clock: Clock = monotonic_ns,
    ) -> None:
        self._model_factory = model_factory
        self._asr_factory = asr_factory
        self._llm_enabled = llm_enabled
        self._tts_enabled = tts_enabled
        self._clock = clock
        self._normalizer: StreamingPcmNormalizer | None = None
        self._processor: VadProcessor | None = None
        self._active_asr: StreamingAsr | None = None
        self._utterance_id = 0
        self._processed_frames = 0
        self._last_reported_frame = 0
        self._peak_probability = 0.0
        self._ended = False

    @property
    def started(self) -> bool:
        return self._normalizer is not None

    def start(self, message: HelloMessage) -> dict[str, Any]:
        if self.started:
            raise ValueError("audio stream is already initialized")
        input_format = PcmInputFormat(message.sample_rate, message.channels, message.sample_width)
        self._normalizer = StreamingPcmNormalizer(input_format)
        self._processor = VadProcessor(self._model_factory())
        return {
            "type": "ready",
            "protocol_version": PROTOCOL_VERSION,
            "input": {
                "sample_rate": message.sample_rate,
                "channels": message.channels,
                "sample_width": message.sample_width,
            },
            "vad": {"sample_rate": 16_000, "channels": 1, "frame_samples": 512, "frame_ms": 32},
            "asr": {"enabled": self._asr_factory is not None},
            "llm": {"enabled": self._llm_enabled},
            "tts": {"enabled": self._tts_enabled},
        }

    def push(self, data: bytes) -> list[dict[str, Any]]:
        if not self.started or self._normalizer is None:
            raise ValueError("audio stream is not initialized")
        if self._ended:
            raise ValueError("audio stream has ended")
        if not data:
            return []
        if len(data) > MAX_AUDIO_CHUNK_BYTES:
            raise ValueError(f"audio chunk exceeds {MAX_AUDIO_CHUNK_BYTES} bytes")
        return self._process_frames(self._normalizer.push(data))

    def finish(self) -> list[dict[str, Any]]:
        if not self.started or self._normalizer is None:
            raise ValueError("audio stream is not initialized")
        if self._ended:
            return []
        self._ended = True
        messages = self._process_frames(self._normalizer.flush(pad=True))
        if self._active_asr is not None:
            self._append_transcript(messages, self._active_asr.finish())
            self._active_asr = None
        messages.append(
            {
                "type": "stopped",
                "processed_frames": self._processed_frames,
                "audio_duration_ms": self._processed_frames * 32,
                "peak_probability": round(self._peak_probability, 6),
            }
        )
        return messages

    def _process_frames(self, frames: tuple[PcmFrame, ...]) -> list[dict[str, Any]]:
        if self._processor is None:
            raise ValueError("audio stream is not initialized")
        messages: list[dict[str, Any]] = []
        latest_probability = 0.0
        latest_energy = -120.0
        for frame in frames:
            probability, event = self._processor.process(frame)
            latest_probability = probability
            latest_energy = frame.rms_dbfs
            self._peak_probability = max(self._peak_probability, probability)
            self._processed_frames += 1
            if event is not None:
                messages.append(self._vad_message(event))

            if event is not None and event.type is VadEventType.SPEECH_START and self._asr_factory is not None:
                self._utterance_id += 1
                self._active_asr = self._asr_factory()
                for pre_roll_frame in event.pre_roll:
                    self._append_transcript(messages, self._active_asr.accept(pre_roll_frame))
            elif self._active_asr is not None:
                self._append_transcript(messages, self._active_asr.accept(frame))

            if event is not None and event.type is VadEventType.SPEECH_END and self._active_asr is not None:
                self._append_transcript(messages, self._active_asr.finish())
                self._active_asr = None

        if self._processed_frames - self._last_reported_frame >= LEVEL_REPORT_FRAMES:
            self._last_reported_frame = self._processed_frames
            messages.append(
                {
                    "type": "level",
                    "processed_frames": self._processed_frames,
                    "audio_duration_ms": self._processed_frames * 32,
                    "probability": round(latest_probability, 6),
                    "peak_probability": round(self._peak_probability, 6),
                    "energy_dbfs": round(latest_energy, 2),
                    "state": self._processor.policy.state.value,
                }
            )
        return messages

    def _vad_message(self, event: VadEvent) -> dict[str, Any]:
        return {
            "type": "vad_event",
            "event": event.type.value,
            "at_ms": event.frame_sequence * 32,
            "probability": round(event.probability, 6),
            "energy_dbfs": round(event.energy_dbfs, 2),
            "noise_floor_dbfs": round(event.noise_floor_dbfs, 2),
            "speech_duration_ms": event.speech_duration_ms,
            "_observed_ns": self._clock(),
        }

    def _append_transcript(self, messages: list[dict[str, Any]], update: TranscriptUpdate | None) -> None:
        if update is None:
            return
        messages.append(
            {
                "type": "transcript",
                "utterance_id": self._utterance_id,
                "text": update.text,
                "is_final": update.is_final,
                "at_ms": self._processed_frames * 32,
                "_observed_ns": self._clock(),
            }
        )

def _browser_asset(name: str) -> str:
    return files("open_voice_agent.browser").joinpath(name).read_text(encoding="utf-8")


def create_browser_app(
    model_path: Path | None = None,
    asr_model_dir: Path | None = None,
    *,
    enable_asr: bool = False,
    model_factory: ModelFactory | None = None,
    asr_factory: AsrFactory | None = None,
    llm_provider: LLMProvider | None = None,
    tts_provider: TTSProvider | None = None,
    own_providers: bool = False,
) -> Any:
    """Create an aiohttp app without importing aiohttp in base installations."""
    try:
        from aiohttp import WSMsgType, web
    except ImportError as error:
        raise RuntimeError("install the 'browser' extra to run the browser demo") from error

    if tts_provider is not None and llm_provider is None:
        raise ValueError("TTS requires an LLM provider in the browser pipeline")

    provider_lifecycle = None
    if llm_provider is not None:
        bindings = [ProviderBinding(ProviderStage.LLM, llm_provider, owned=own_providers)]
        if tts_provider is not None:
            bindings.append(ProviderBinding(ProviderStage.TTS, tts_provider, owned=own_providers))
        provider_lifecycle = ProviderLifecycleManager(tuple(bindings))
    session_ids = count(1)

    resolved_factory = model_factory
    if resolved_factory is None:
        verified_model = ensure_silero_model(model_path)

        def resolved_factory() -> VadProbabilityModel:
            return SileroVadOnnx(verified_model)

    resolved_asr_factory = asr_factory
    if resolved_asr_factory is None and (enable_asr or asr_model_dir is not None):
        from open_voice_agent.asr import SherpaOnnxRecognizer, ensure_x_asr_model

        verified_asr_model = ensure_x_asr_model(asr_model_dir)
        asr_recognizer = SherpaOnnxRecognizer.from_model_dir(verified_asr_model)
        resolved_asr_factory = asr_recognizer.create_stream

    async def index(_: Any) -> Any:
        return web.Response(text=_browser_asset("index.html"), content_type="text/html", headers=_security_headers())

    async def asset(request: Any) -> Any:
        name = request.match_info["name"]
        allowed = {
            "app.js": "application/javascript",
            "audio-worklet.js": "application/javascript",
            "styles.css": "text/css",
        }
        if name not in allowed:
            raise web.HTTPNotFound()
        return web.Response(text=_browser_asset(name), content_type=allowed[name], headers=_security_headers())

    async def health(_: Any) -> Any:
        return web.json_response(
            {"status": "ok", "version": __version__, "browser_protocol_version": PROTOCOL_VERSION}
        )

    async def websocket(request: Any) -> Any:
        origin = request.headers.get("Origin")
        if origin is not None and urlsplit(origin).netloc.lower() != request.host.lower():
            raise web.HTTPForbidden(text="WebSocket origin must match the diagnostics server")
        socket = web.WebSocketResponse(heartbeat=20, max_msg_size=MAX_AUDIO_CHUNK_BYTES)
        await socket.prepare(request)
        session = BrowserVadSession(
            resolved_factory,
            resolved_asr_factory,
            llm_enabled=llm_provider is not None,
            tts_enabled=tts_provider is not None,
        )
        send_lock = asyncio.Lock()
        speech_start_ns: int | None = None
        speech_end_ns: int | None = None

        async def emit(payload: dict[str, object]) -> None:
            async with send_lock:
                if not socket.closed:
                    await socket.send_json(payload)

        async def emit_audio(frame: AudioFrame) -> None:
            await emit(
                {
                    "type": "audio_frame",
                    "turn_id": int(str(frame.round_id).removeprefix("browser-turn-")),
                    "frame_id": frame.frame_id,
                    "encoding": "pcm_s16le",
                    "sample_rate": frame.sample_rate,
                    "channels": frame.channels,
                    "sample_width": frame.sample_width,
                    "duration_ms": frame.duration_ms,
                    "payload": base64.b64encode(frame.payload).decode("ascii"),
                }
            )

        async def reject_protocol(error: BrowserProtocolError, *, close_code: int = 1003) -> None:
            await emit(error.as_message())
            await socket.close(code=close_code, message=b"invalid protocol message")

        agent_session = (
            AgentSession(
                f"browser-{next(session_ids)}",
                llm=llm_provider,
                emit=emit,
                tts=tts_provider,
                emit_audio=emit_audio if tts_provider is not None else None,
                provider_lifecycle=provider_lifecycle,
                round_id_factory=lambda turn_id: f"browser-turn-{turn_id}",
            )
            if llm_provider is not None
            else None
        )

        async def send_responses(responses: list[dict[str, Any]]) -> None:
            nonlocal speech_start_ns, speech_end_ns
            for response in responses:
                observed_ns = response.pop("_observed_ns", None)
                if not isinstance(observed_ns, int):
                    observed_ns = monotonic_ns()
                if (
                    agent_session is not None
                    and response.get("type") == "vad_event"
                    and response.get("event") == "speech_start"
                ):
                    speech_start_ns = observed_ns
                    speech_end_ns = None
                    interrupted = await agent_session.interrupt(reason="user_speech")
                    if interrupted is not None:
                        await emit({"type": "assistant_cancelled", "turn_id": interrupted, "reason": "user_speech"})
                await emit(response)
                if response.get("type") == "vad_event" and response.get("event") == "speech_end":
                    speech_end_ns = observed_ns
                if (
                    agent_session is not None
                    and response.get("type") == "transcript"
                    and response.get("is_final") is True
                    and isinstance(response.get("text"), str)
                    and response["text"].strip()
                ):
                    initial = {
                        "speech_start": speech_start_ns or observed_ns,
                        "speech_end": speech_end_ns or observed_ns,
                        "asr_final": observed_ns,
                    }
                    await agent_session.start_turn(response["text"], initial_milestones=initial)
                    speech_start_ns = None
                    speech_end_ns = None

        try:
            async for message in socket:
                if message.type is WSMsgType.TEXT:
                    try:
                        payload = json.loads(message.data)
                        if not isinstance(payload, dict):
                            raise BrowserProtocolError("invalid_message", "text message must be a JSON object")
                        if not session.started:
                            await emit(session.start(parse_hello_message(payload)))
                            continue

                        control = parse_control_message(payload)
                        if isinstance(control, StopMessage):
                            await send_responses(session.finish())
                            await socket.close(code=1000, message=b"stream complete")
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
                elif message.type is WSMsgType.BINARY:
                    try:
                        await send_responses(session.push(message.data))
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


def run_browser_server(
    host: str,
    port: int,
    model_path: Path | None = None,
    asr_model_dir: Path | None = None,
    *,
    enable_asr: bool = False,
    enable_llm: bool = False,
    ollama_url: str = "http://127.0.0.1:11434",
    llm_model: str = "qwen3:4b-instruct",
    enable_tts: bool = False,
    tts_model_dir: Path | None = None,
    tts_speaker: int = 30,
    tts_speed: float = 1.0,
) -> None:
    """Run the local diagnostics server until interrupted."""
    try:
        from aiohttp import web
    except ImportError as error:
        raise RuntimeError("install the 'browser' extra to run the browser demo") from error
    llm_provider = None
    if enable_llm:
        llm_provider = OllamaStreamingLlm(base_url=ollama_url, model=llm_model)
    tts_provider = None
    if enable_tts:
        if llm_provider is None:
            raise ValueError("--tts requires --llm")
        from open_voice_agent.tts import KokoroStreamingTts, ensure_kokoro_model

        verified_tts_model = ensure_kokoro_model(tts_model_dir)
        tts_provider = KokoroStreamingTts.from_model_dir(
            verified_tts_model,
            speaker_id=tts_speaker,
            speed=tts_speed,
        )
    web.run_app(
        create_browser_app(
            model_path,
            asr_model_dir,
            enable_asr=enable_asr,
            llm_provider=llm_provider,
            tts_provider=tts_provider,
            own_providers=True,
        ),
        host=host,
        port=port,
        print=None,
    )
