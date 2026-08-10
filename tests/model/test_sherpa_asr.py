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
