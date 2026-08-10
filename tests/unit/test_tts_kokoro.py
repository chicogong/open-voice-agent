import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from open_voice_agent.tts.kokoro import KokoroStreamingTts
from open_voice_agent.tts.model_store import KokoroModelFiles


class Config:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def validate(self):
        return True


class FakeOfflineTts:
    last = None

    def __init__(self, config):
        self.config = config
        self.sample_rate = 24_000
        self.num_speakers = 103
        self.callback_results = []
        FakeOfflineTts.last = self

    def generate(self, *, text, sid, speed, callback):
        assert text == "你好。"
        assert sid == 30
        assert speed == 1.0
        self.callback_results.append(callback(np.asarray([0.0, 0.5, -0.5], dtype=np.float32), 0.5))
        self.callback_results.append(callback(np.asarray([0.25, -0.25], dtype=np.float32), 1.0))


def _files(tmp_path: Path) -> KokoroModelFiles:
    return KokoroModelFiles(
        model=tmp_path / "model",
        voices=tmp_path / "voices",
        tokens=tmp_path / "tokens",
        data_dir=tmp_path / "data",
        lexicon_us=tmp_path / "us",
        lexicon_zh=tmp_path / "zh",
        rule_fsts=(tmp_path / "phone", tmp_path / "date", tmp_path / "number"),
    )


def test_kokoro_emits_pcm_frames_and_marks_only_completed_text(monkeypatch, tmp_path: Path) -> None:
    fake_module = SimpleNamespace(
        OfflineTtsConfig=Config,
        OfflineTtsModelConfig=Config,
        OfflineTtsKokoroModelConfig=Config,
        OfflineTts=FakeOfflineTts,
    )
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_module)

    async def scenario() -> None:
        provider = KokoroStreamingTts(_files(tmp_path))
        frames = [frame async for frame in provider.synthesize(" 你好。 ", round_id="round")]

        assert len(frames) == 2
        assert frames[0].text == ""
        assert frames[1].text == "你好。"
        assert frames[0].sample_rate == 24_000
        assert len(frames[0].payload) == 6
        assert FakeOfflineTts.last.callback_results == [1, 1]
        assert [frame async for frame in provider.synthesize("  ", round_id="round")] == []

    asyncio.run(scenario())


def test_kokoro_validates_options(monkeypatch, tmp_path: Path) -> None:
    fake_module = SimpleNamespace(
        OfflineTtsConfig=Config,
        OfflineTtsModelConfig=Config,
        OfflineTtsKokoroModelConfig=Config,
        OfflineTts=FakeOfflineTts,
    )
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_module)

    with pytest.raises(ValueError, match="speaker_id"):
        KokoroStreamingTts(_files(tmp_path), speaker_id=-1)
    with pytest.raises(ValueError, match="speed"):
        KokoroStreamingTts(_files(tmp_path), speed=0)
    with pytest.raises(ValueError, match="num_threads"):
        KokoroStreamingTts(_files(tmp_path), num_threads=0)
    with pytest.raises(ValueError, match="below"):
        KokoroStreamingTts(_files(tmp_path), speaker_id=103)


def test_kokoro_rejects_non_finite_model_audio(monkeypatch, tmp_path: Path) -> None:
    class NonFiniteTts(FakeOfflineTts):
        def generate(self, *, text, sid, speed, callback):
            assert callback(np.asarray([np.nan], dtype=np.float32), 1.0) == 0

    fake_module = SimpleNamespace(
        OfflineTtsConfig=Config,
        OfflineTtsModelConfig=Config,
        OfflineTtsKokoroModelConfig=Config,
        OfflineTts=NonFiniteTts,
    )
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_module)

    async def scenario() -> None:
        provider = KokoroStreamingTts(_files(tmp_path))
        with pytest.raises(RuntimeError, match="non-finite"):
            _ = [frame async for frame in provider.synthesize("你好。", round_id="round")]

    asyncio.run(scenario())
