from pathlib import Path
from types import SimpleNamespace

import pytest

import open_voice_agent.asr.ffvoice as ffvoice_module
from open_voice_agent.asr.ffvoice import FfVoiceAsrConfig, FfVoiceBufferedAsr, FfVoiceLiveAsr
from open_voice_agent.runtime.providers import CancellationMode
from open_voice_agent.vad.frame import PcmFrame


class Backend:
    def __init__(self) -> None:
        self.calls = []

    def transcribe_buffer(self, audio_array):
        self.calls.append(audio_array.copy())
        return [SimpleNamespace(text=" 你好 "), SimpleNamespace(text="世界 ")]


def test_ffvoice_buffers_canonical_frames_and_returns_one_final_transcript() -> None:
    backend = Backend()
    provider = FfVoiceBufferedAsr(backend)
    stream = provider.create_stream()

    assert stream.accept(PcmFrame(0, b"\x01\x00" * 512)) is None
    assert stream.accept(PcmFrame(1, b"\x02\x00" * 512)) is None
    assert stream.finish().text == "你好 世界"
    assert stream.finish() is None
    assert backend.calls[0].shape == (1024,)
    assert provider.capabilities.streaming_output is False
    assert provider.capabilities.cancellation is CancellationMode.NONE


def test_ffvoice_stream_reset_discards_previous_audio() -> None:
    backend = Backend()
    stream = FfVoiceBufferedAsr(backend).create_stream()
    stream.accept(PcmFrame(0, b"\x01\x00" * 512))
    stream.reset()
    stream.accept(PcmFrame(0, b"\x02\x00" * 512))
    stream.finish()

    assert backend.calls[0].shape == (512,)


def test_ffvoice_rejects_audio_after_finish() -> None:
    stream = FfVoiceBufferedAsr(Backend()).create_stream()
    stream.finish()
    with pytest.raises(RuntimeError, match="after finish"):
        stream.accept(PcmFrame(0, b"\x00\x00" * 512))


def test_ffvoice_config_rejects_invalid_runtime_settings() -> None:
    with pytest.raises(ValueError, match="language"):
        FfVoiceAsrConfig(Path("model.bin"), language=" ")
    with pytest.raises(ValueError, match="num_threads"):
        FfVoiceAsrConfig(Path("model.bin"), num_threads=0)
    with pytest.raises(ValueError, match="partial_interval"):
        FfVoiceAsrConfig(Path("model.bin"), partial_interval_ms=0)


def test_ffvoice_buffered_builds_backend_from_typed_config(tmp_path: Path, monkeypatch) -> None:
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")
    captured = SimpleNamespace(config=None)

    class WhisperConfig:
        pass

    class WhisperASR:
        def __init__(self, config) -> None:
            captured.config = config

        def initialize(self) -> bool:
            return True

        def get_last_error(self) -> str:
            return ""

    fake_module = SimpleNamespace(WhisperConfig=WhisperConfig, WhisperASR=WhisperASR)
    monkeypatch.setattr(ffvoice_module, "import_module", lambda name: fake_module)

    provider = FfVoiceBufferedAsr.from_config(
        FfVoiceAsrConfig(model, language="zh", num_threads=2)
    )

    assert provider.create_stream() is not None
    assert captured.config.model_path == str(model)
    assert captured.config.language == "zh"
    assert captured.config.n_threads == 2
    assert captured.config.input_sample_rate == 16_000
    assert captured.config.print_progress is False


def test_ffvoice_live_builds_backend_from_typed_config(tmp_path: Path, monkeypatch) -> None:
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")
    captured = SimpleNamespace(config=None)

    class LiveCaptionerConfig:
        def __init__(self) -> None:
            self.whisper = SimpleNamespace()
            self.vad = SimpleNamespace()

    class LiveCaptioner:
        def __init__(self, config) -> None:
            captured.config = config
            self.callback = None

        def initialize(self) -> bool:
            return True

        def get_last_error(self) -> str:
            return ""

        def set_callback(self, callback) -> None:
            self.callback = callback

        def start(self) -> bool:
            return True

        def stop(self) -> None:
            pass

        def cancel_current_utterance(self) -> None:
            pass

        def reset(self) -> bool:
            return True

        def feed_audio(self, audio_array) -> int:
            return audio_array.size

    fake_module = SimpleNamespace(
        CaptionEventType=SimpleNamespace(Final="final"),
        LiveCaptioner=LiveCaptioner,
        LiveCaptionerConfig=LiveCaptionerConfig,
    )
    monkeypatch.setattr(ffvoice_module, "import_module", lambda name: fake_module)

    provider = FfVoiceLiveAsr.from_config(
        FfVoiceAsrConfig(model, language="en", num_threads=3, partial_interval_ms=250)
    )
    stream = provider.create_stream()
    stream.reset()

    assert captured.config.whisper.model_path == str(model)
    assert captured.config.whisper.language == "en"
    assert captured.config.whisper.n_threads == 3
    assert captured.config.sample_rate == 16_000
    assert captured.config.partial_interval_ms == 250
    assert captured.config.vad.min_speech_frames == 1
    assert captured.config.vad.min_silence_frames == 1_000_000


class LiveBackend:
    def __init__(self) -> None:
        self.callback = None
        self.running = False
        self.cancelled = 0
        self.reset_count = 0
        self.feeds = []

    def set_callback(self, callback) -> None:
        self.callback = callback

    def start(self) -> bool:
        self.running = True
        return True

    def stop(self) -> None:
        self.running = False

    def cancel_current_utterance(self) -> None:
        self.cancelled += 1

    def reset(self) -> bool:
        self.reset_count += 1
        return True

    def feed_audio(self, audio_array) -> int:
        self.feeds.append(audio_array.copy())
        return audio_array.size

    def get_last_error(self) -> str:
        return ""

    def emit(self, text: str, event_type: str) -> None:
        self.callback(SimpleNamespace(text=text, type=event_type))


def test_ffvoice_live_stream_emits_partial_then_final_and_reuses_model() -> None:
    backend = LiveBackend()
    provider = FfVoiceLiveAsr(backend, final_event_type="final")
    stream = provider.create_stream()

    backend.emit(" partial ", "partial")
    update = stream.accept(PcmFrame(0, b"\x01\x00" * 512))
    assert update is not None
    assert (update.text, update.is_final) == ("partial", False)
    backend.emit(" first final ", "final")
    backend.emit(" next partial ", "partial")
    update = stream.accept(PcmFrame(1, b"\x02\x00" * 512))
    assert update is not None
    assert (update.text, update.is_final) == ("first final next partial", False)
    backend.emit(" second final ", "final")
    final = stream.finish()

    assert final is not None
    assert (final.text, final.is_final) == ("first final second final", True)
    assert backend.feeds[0].shape == (512,)
    assert provider.capabilities.streaming_output is True
    assert provider.capabilities.cancellation is CancellationMode.COOPERATIVE
    assert provider.create_stream().reset() is None
    assert backend.reset_count == 3


def test_ffvoice_live_provider_rejects_concurrent_streams() -> None:
    provider = FfVoiceLiveAsr(LiveBackend(), final_event_type="final")
    stream = provider.create_stream()
    with pytest.raises(RuntimeError, match="one active"):
        provider.create_stream()
    stream.reset()


def test_ffvoice_live_reset_cancels_compute_and_discards_events() -> None:
    backend = LiveBackend()
    provider = FfVoiceLiveAsr(backend, final_event_type="final")
    stream = provider.create_stream()
    backend.emit("stale", "partial")

    stream.reset()

    assert backend.cancelled == 1
    assert backend.running is False
    replacement = provider.create_stream()
    assert replacement.accept(PcmFrame(0, b"\x02\x00" * 512)) is None
    replacement.reset()
