import os
from pathlib import Path

import pytest

from open_voice_agent.asr import SherpaOnnxRecognizer, validate_asr_wave

MODEL_DIR = os.environ.get("OVA_ASR_MODEL_DIR")
SAMPLE_PATH = os.environ.get("OVA_ASR_SAMPLE")
pytestmark = pytest.mark.asr_model


@pytest.mark.skipif(not MODEL_DIR or not SAMPLE_PATH, reason="ASR model validation paths are not set")
def test_real_sherpa_model_streams_partial_and_final_text() -> None:
    recognizer = SherpaOnnxRecognizer.from_model_dir(Path(MODEL_DIR or ""))

    report = validate_asr_wave(Path(SAMPLE_PATH or ""), recognizer.create_stream())

    assert report.audio_duration_ms > 1_000
    assert report.partial_updates > 0
    assert report.final_text.strip()
    assert report.realtime_factor < 0.5


@pytest.mark.skipif(not MODEL_DIR or not os.getenv("OVA_COMMAND_REGRESSION"), reason="opt-in macOS voice corpus")
def test_short_mandarin_commands_keep_final_syllable(tmp_path: Path) -> None:
    """Run on a Mac with Tingting and ffmpeg. Do not pad the generated WAV."""
    import subprocess

    recognizer = SherpaOnnxRecognizer.from_model_dir(Path(MODEL_DIR or ""))
    for question in (
        "请帮我找到导出按钮",
        "那设置在哪",
        "请帮我打开偏好设置",
        "先不要点击",
        "切换到下一个窗口",
        "保存为文档",
        "在哪里关闭麦克风",
        "回到上一步",
    ):
        raw, wav = tmp_path / "question.aiff", tmp_path / "question.wav"
        subprocess.run(["say", "-v", "Tingting", "-o", str(raw), question], check=True)
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-i", str(raw), "-ac", "1", "-ar", "16000", "-y", str(wav)],
            check=True,
        )
        assert validate_asr_wave(wav, recognizer.create_stream()).final_text == question
