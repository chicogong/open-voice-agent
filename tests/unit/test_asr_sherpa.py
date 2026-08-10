from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from open_voice_agent.asr.sherpa import SherpaOnnxStreamingAsr
from open_voice_agent.vad.frame import PCM_FRAME_BYTES, PcmFrame


class FakeStream:
    def __init__(self) -> None:
        self.chunks = 0
        self.decoded = 0
        self.finished = False

    def accept_waveform(self, sample_rate: int, samples: Any) -> None:
        assert sample_rate == 16_000
        assert samples.dtype == np.float32
        self.chunks += 1

    def input_finished(self) -> None:
        self.finished = True


class FakeRecognizer:
    def create_stream(self) -> FakeStream:
        return FakeStream()

    def is_ready(self, stream: FakeStream) -> bool:
        return stream.decoded < stream.chunks

    def decode_stream(self, stream: FakeStream) -> None:
        stream.decoded += 1

    def get_result(self, stream: FakeStream) -> str:
        if stream.decoded >= 2:
            return "你好"
        return ""


def test_sherpa_stream_emits_changed_partial_and_one_final() -> None:
    stream = SherpaOnnxStreamingAsr(FakeRecognizer())
    frame = PcmFrame(sequence=0, data=bytes(PCM_FRAME_BYTES))

    assert stream.accept(frame) is None
    partial = stream.accept(PcmFrame(sequence=1, data=bytes(PCM_FRAME_BYTES)))
    assert partial is not None
    assert partial.text == "你好"
    assert partial.is_final is False
    assert stream.accept(PcmFrame(sequence=2, data=bytes(PCM_FRAME_BYTES))) is None

    final = stream.finish()
    assert final is not None
    assert final.text == "你好"
    assert final.is_final is True
    assert stream.finish() is None
    with pytest.raises(RuntimeError, match="after finish"):
        stream.accept(frame)

    stream.reset()
    assert stream.accept(frame) is None
