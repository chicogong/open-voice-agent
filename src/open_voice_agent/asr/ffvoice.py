"""Optional buffered and live adapters for ffvoice-engine."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from threading import Lock
from typing import Any, Protocol

from open_voice_agent.asr.model import TranscriptUpdate
from open_voice_agent.runtime.providers import CancellationMode, ProviderCapabilities, ProviderStage
from open_voice_agent.vad.frame import PCM_SAMPLE_RATE, PcmFrame


class FfVoiceSegment(Protocol):
    text: str


class FfVoiceBackend(Protocol):
    def transcribe_buffer(self, audio_array: object) -> Sequence[FfVoiceSegment]: ...


class FfVoiceCaptionEvent(Protocol):
    type: object
    text: str


class FfVoiceLiveBackend(Protocol):
    def set_callback(self, callback: object) -> None: ...
    def start(self) -> bool: ...
    def stop(self) -> None: ...
    def cancel_current_utterance(self) -> None: ...
    def reset(self) -> bool: ...
    def feed_audio(self, audio_array: object) -> int: ...
    def get_last_error(self) -> str: ...


@dataclass(frozen=True, slots=True)
class FfVoiceAsrConfig:
    """Transport-neutral construction settings shared by both ffvoice adapters."""

    model_path: Path
    language: str = "auto"
    num_threads: int = 4
    partial_interval_ms: int = 500

    def __post_init__(self) -> None:
        if not self.language.strip():
            raise ValueError("language must not be empty")
        if self.num_threads <= 0:
            raise ValueError("num_threads must be positive")
        if self.partial_interval_ms <= 0:
            raise ValueError("partial_interval_ms must be positive")

    def require_model(self) -> Path:
        if not self.model_path.is_file():
            raise FileNotFoundError(self.model_path)
        return self.model_path


class FfVoiceBufferedAsr:
    """Accept canonical frames incrementally and run Whisper once at utterance end."""

    capabilities = ProviderCapabilities(
        stage=ProviderStage.ASR,
        streaming_input=True,
        streaming_output=False,
        cancellation=CancellationMode.NONE,
        languages=("auto", "zh", "en"),
        sample_rates=(PCM_SAMPLE_RATE,),
    )

    def __init__(self, backend: FfVoiceBackend) -> None:
        self._backend = backend

    @classmethod
    def from_model_path(
        cls,
        model_path: Path,
        *,
        language: str = "auto",
        num_threads: int = 4,
    ) -> FfVoiceBufferedAsr:
        return cls.from_config(
            FfVoiceAsrConfig(model_path=model_path, language=language, num_threads=num_threads)
        )

    @classmethod
    def from_config(cls, settings: FfVoiceAsrConfig) -> FfVoiceBufferedAsr:
        model_path = settings.require_model()
        try:
            ffvoice: Any = import_module("ffvoice")
        except ImportError as error:
            raise RuntimeError("install the 'ffvoice' extra to use FfVoiceBufferedAsr") from error

        config = ffvoice.WhisperConfig()
        config.model_path = str(model_path)
        config.language = settings.language
        config.n_threads = settings.num_threads
        config.input_sample_rate = PCM_SAMPLE_RATE
        config.print_progress = False
        backend: Any = ffvoice.WhisperASR(config)
        if not backend.initialize():
            detail = str(backend.get_last_error()).strip()
            raise RuntimeError(f"ffvoice failed to initialize: {detail or 'unknown error'}")
        return cls(backend)

    def create_stream(self) -> FfVoiceBufferedStream:
        return FfVoiceBufferedStream(self._backend)


class FfVoiceBufferedStream:
    def __init__(self, backend: FfVoiceBackend) -> None:
        self._backend = backend
        self._audio = bytearray()
        self._ended = False

    def accept(self, frame: PcmFrame) -> TranscriptUpdate | None:
        if self._ended:
            raise RuntimeError("cannot accept audio after finish; call reset first")
        self._audio.extend(frame.data)
        return None

    def finish(self) -> TranscriptUpdate | None:
        if self._ended:
            return None
        self._ended = True
        if not self._audio:
            return TranscriptUpdate("", is_final=True)
        try:
            import numpy as np
        except ImportError as error:
            raise RuntimeError("install the 'ffvoice' extra to use FfVoiceBufferedAsr") from error
        samples = np.frombuffer(self._audio, dtype="<i2")
        segments = self._backend.transcribe_buffer(samples)
        text = " ".join(segment.text.strip() for segment in segments if segment.text.strip())
        return TranscriptUpdate(text, is_final=True)

    def reset(self) -> None:
        self._audio.clear()
        self._ended = False


class FfVoiceLiveAsr:
    """Reuse one loaded LiveCaptioner across sequential OVA utterances."""

    capabilities = ProviderCapabilities(
        stage=ProviderStage.ASR,
        streaming_input=True,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
        languages=("auto", "zh", "en"),
        sample_rates=(PCM_SAMPLE_RATE,),
    )

    def __init__(self, backend: FfVoiceLiveBackend, *, final_event_type: object) -> None:
        self._backend = backend
        self._final_event_type = final_event_type
        self._lease_lock = Lock()
        self._stream_active = False

    @classmethod
    def from_model_path(
        cls,
        model_path: Path,
        *,
        language: str = "auto",
        num_threads: int = 4,
        partial_interval_ms: int = 500,
    ) -> FfVoiceLiveAsr:
        return cls.from_config(
            FfVoiceAsrConfig(
                model_path=model_path,
                language=language,
                num_threads=num_threads,
                partial_interval_ms=partial_interval_ms,
            )
        )

    @classmethod
    def from_config(cls, settings: FfVoiceAsrConfig) -> FfVoiceLiveAsr:
        model_path = settings.require_model()
        try:
            ffvoice: Any = import_module("ffvoice")
        except ImportError as error:
            raise RuntimeError("install the 'ffvoice' extra to use FfVoiceLiveAsr") from error
        if not all(
            hasattr(ffvoice, name)
            for name in ("LiveCaptioner", "LiveCaptionerConfig", "CaptionEventType")
        ):
            raise RuntimeError(
                "FfVoiceLiveAsr requires a ffvoice build with the v0.9 live-caption API"
            )

        config = ffvoice.LiveCaptionerConfig()
        config.whisper.model_path = str(model_path)
        config.whisper.language = settings.language
        config.whisper.n_threads = settings.num_threads
        config.whisper.input_sample_rate = PCM_SAMPLE_RATE
        config.sample_rate = PCM_SAMPLE_RATE
        config.channels = 1
        config.partial_interval_ms = settings.partial_interval_ms
        config.suppress_whisper_progress = True
        # OVA already owns utterance endpointing. Start on the first speech
        # batch and keep internal silence from splitting one OVA utterance into
        # tiny Whisper jobs; LiveCaptioner's max-segment bound remains active.
        config.vad.min_speech_frames = 1
        config.vad.min_silence_frames = 1_000_000
        backend: Any = ffvoice.LiveCaptioner(config)
        if not backend.initialize():
            detail = str(backend.get_last_error()).strip()
            raise RuntimeError(f"ffvoice failed to initialize: {detail or 'unknown error'}")
        return cls(backend, final_event_type=ffvoice.CaptionEventType.Final)

    def create_stream(self) -> FfVoiceLiveStream:
        with self._lease_lock:
            if self._stream_active:
                raise RuntimeError("ffvoice supports only one active ASR stream per loaded model")
            if not self._backend.reset():
                detail = self._backend.get_last_error().strip()
                raise RuntimeError(f"ffvoice failed to reset: {detail or 'unknown error'}")
            stream = FfVoiceLiveStream(self, self._backend, self._final_event_type)
            self._backend.set_callback(stream._on_caption)
            if not self._backend.start():
                detail = self._backend.get_last_error().strip()
                raise RuntimeError(f"ffvoice failed to start: {detail or 'unknown error'}")
            self._stream_active = True
            return stream

    def _release_stream(self) -> None:
        with self._lease_lock:
            self._stream_active = False


class FfVoiceLiveStream:
    def __init__(
        self,
        provider: FfVoiceLiveAsr,
        backend: FfVoiceLiveBackend,
        final_event_type: object,
    ) -> None:
        self._provider = provider
        self._backend = backend
        self._final_event_type = final_event_type
        self._event_lock = Lock()
        self._partials: list[TranscriptUpdate] = []
        self._finals: list[TranscriptUpdate] = []
        self._ended = False

    def _on_caption(self, event: FfVoiceCaptionEvent) -> None:
        text = event.text.strip()
        is_final = event.type == self._final_event_type
        with self._event_lock:
            if is_final:
                self._finals.append(TranscriptUpdate(text, is_final=True))
                return
            prefix = " ".join(update.text for update in self._finals if update.text)
            combined = " ".join(part for part in (prefix, text) if part)
            self._partials.append(TranscriptUpdate(combined, is_final=False))

    def accept(self, frame: PcmFrame) -> TranscriptUpdate | None:
        if self._ended:
            raise RuntimeError("cannot accept audio after finish")
        try:
            import numpy as np
        except ImportError as error:
            raise RuntimeError("install the 'ffvoice' extra to use FfVoiceLiveAsr") from error
        samples = np.frombuffer(frame.data, dtype="<i2")
        written = self._backend.feed_audio(samples)
        if written != samples.size:
            raise RuntimeError(f"ffvoice input overflow: accepted {written}/{samples.size} samples")
        with self._event_lock:
            if not self._partials:
                return None
            latest = self._partials[-1]
            self._partials.clear()
            return latest

    def finish(self) -> TranscriptUpdate | None:
        if self._ended:
            return None
        self._ended = True
        try:
            self._backend.stop()
            with self._event_lock:
                text = " ".join(update.text for update in self._finals if update.text)
                return TranscriptUpdate(text, is_final=True)
        finally:
            self._provider._release_stream()

    def reset(self) -> None:
        if self._ended:
            return
        self._ended = True
        try:
            self._backend.cancel_current_utterance()
            self._backend.stop()
            if not self._backend.reset():
                detail = self._backend.get_last_error().strip()
                raise RuntimeError(f"ffvoice failed to reset: {detail or 'unknown error'}")
            with self._event_lock:
                self._partials.clear()
                self._finals.clear()
        finally:
            self._provider._release_stream()
