"""True-streaming sherpa-onnx transducer adapter."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from open_voice_agent.asr.model import TranscriptUpdate
from open_voice_agent.asr.model_store import XAsrModelFiles
from open_voice_agent.runtime.providers import CancellationMode, ProviderCapabilities, ProviderStage
from open_voice_agent.vad.frame import PCM_SAMPLE_RATE, PcmFrame

_CJK_PUNCT_SPACE_RE = re.compile(r"([，。！？；：、])\s+")
# Flush the final transducer chunk even when a short command ends abruptly.
# Synthetic zeros are decoded immediately, never slept in wall-clock time.
_TAIL_PADDING_SECONDS = 0.64


def _normalize_transcript(text: str) -> str:
    return _CJK_PUNCT_SPACE_RE.sub(r"\1", text.strip())


class SherpaOnnxRecognizer:
    """Share immutable model sessions while creating one stream per utterance."""

    capabilities = ProviderCapabilities(
        stage=ProviderStage.ASR,
        streaming_input=True,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
        languages=("zh", "en"),
        sample_rates=(PCM_SAMPLE_RATE,),
    )

    def __init__(self, files: XAsrModelFiles, *, num_threads: int = 2) -> None:
        try:
            import sherpa_onnx
        except ImportError as error:
            message = "install the 'asr' extra, including its native core, to use SherpaOnnxRecognizer"
            raise RuntimeError(message) from error

        self._recognizer: Any = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(files.tokens),
            encoder=str(files.encoder),
            decoder=str(files.decoder),
            joiner=str(files.joiner),
            num_threads=num_threads,
            sample_rate=PCM_SAMPLE_RATE,
            feature_dim=80,
            decoding_method="greedy_search",
            model_type="zipformer2",
        )

    @classmethod
    def from_model_dir(cls, model_dir: Path, *, num_threads: int = 2) -> SherpaOnnxRecognizer:
        return cls(XAsrModelFiles.from_directory(model_dir), num_threads=num_threads)

    def create_stream(self) -> SherpaOnnxStreamingAsr:
        return SherpaOnnxStreamingAsr(self._recognizer)


class SherpaOnnxStreamingAsr:
    def __init__(self, recognizer: Any) -> None:
        self._recognizer = recognizer
        self._np: Any
        try:
            import numpy as np
        except ImportError as error:
            raise RuntimeError("install the 'asr' extra to use SherpaOnnxStreamingAsr") from error
        self._np = np
        self._stream: Any
        self._last_text = ""
        self._ended = False
        self.reset()

    def accept(self, frame: PcmFrame) -> TranscriptUpdate | None:
        if self._ended:
            raise RuntimeError("cannot accept audio after finish; call reset first")
        samples = self._np.frombuffer(frame.data, dtype="<i2").astype(self._np.float32) / 32768.0
        self._stream.accept_waveform(PCM_SAMPLE_RATE, samples)
        self._decode_ready()
        text = _normalize_transcript(str(self._recognizer.get_result(self._stream)))
        if not text or text == self._last_text:
            return None
        self._last_text = text
        return TranscriptUpdate(text=text, is_final=False)

    def finish(self) -> TranscriptUpdate | None:
        if self._ended:
            return None
        self._ended = True
        tail_samples = self._np.zeros(int(PCM_SAMPLE_RATE * _TAIL_PADDING_SECONDS), dtype=self._np.float32)
        self._stream.accept_waveform(PCM_SAMPLE_RATE, tail_samples)
        self._stream.input_finished()
        self._decode_ready()
        text = _normalize_transcript(str(self._recognizer.get_result(self._stream)))
        self._last_text = text
        return TranscriptUpdate(text=text, is_final=True)

    def reset(self) -> None:
        self._stream = self._recognizer.create_stream()
        self._last_text = ""
        self._ended = False

    def _decode_ready(self) -> None:
        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)
