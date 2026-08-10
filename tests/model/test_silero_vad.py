import os
import random
import struct
import wave
from pathlib import Path

import numpy as np
import pytest
import soxr

from open_voice_agent.audio import PcmInputFormat, StreamingPcmNormalizer
from open_voice_agent.vad.comparison import VadModelSpec, compare_vad
from open_voice_agent.vad.evaluation import validate_wave
from open_voice_agent.vad.frame import PCM_FRAME_BYTES, PcmFrame
from open_voice_agent.vad.processor import VadProcessor
from open_voice_agent.vad.silero import SileroVadOnnx

MODEL_PATH = os.environ.get("OVA_SILERO_MODEL")
SAMPLE_PATH = os.environ.get("OVA_VAD_SAMPLE")
pytestmark = pytest.mark.model


@pytest.mark.skipif(not MODEL_PATH, reason="OVA_SILERO_MODEL is not set")
def test_real_model_scores_silence_as_nonspeech() -> None:
    model = SileroVadOnnx(Path(MODEL_PATH or ""))

    probability = model.probability(PcmFrame(sequence=0, data=bytes(PCM_FRAME_BYTES)))

    assert probability < 0.1


@pytest.mark.skipif(not MODEL_PATH, reason="OVA_SILERO_MODEL is not set")
def test_real_model_rejects_deterministic_broadband_noise() -> None:
    model = SileroVadOnnx(Path(MODEL_PATH or ""))
    randomizer = random.Random(7)
    probabilities = []
    for sequence in range(100):
        samples = [randomizer.randint(-8_000, 8_000) for _ in range(512)]
        data = struct.pack("<512h", *samples)
        probabilities.append(model.probability(PcmFrame(sequence=sequence, data=data)))

    assert max(probabilities) < 0.5


@pytest.mark.skipif(not MODEL_PATH or not SAMPLE_PATH, reason="model validation paths are not set")
def test_real_model_replays_official_speech_sample() -> None:
    processor = VadProcessor(SileroVadOnnx(Path(MODEL_PATH or "")))

    report = validate_wave(Path(SAMPLE_PATH or ""), processor)

    assert report.audio_duration_ms == 60_000
    assert report.processed_frames == 1_875
    assert report.probability_max > 0.99
    assert report.probability_min < 0.1
    assert report.speech_frames > 1_000
    assert len(report.segments) >= 1
    assert report.realtime_factor < 0.1


@pytest.mark.skipif(not MODEL_PATH or not SAMPLE_PATH, reason="model validation paths are not set")
def test_real_model_compares_all_parameter_profiles() -> None:
    results = compare_vad(
        Path(SAMPLE_PATH or ""),
        (VadModelSpec(label="model", path=Path(MODEL_PATH or "")),),
    )

    assert [result.profile for result in results] == [
        "responsive",
        "historical-base",
        "historical-promoted",
        "historical-dynamic",
    ]
    assert all(result.segment_count > 0 for result in results)
    assert all(result.model_speech_coverage > 0.95 for result in results)
    assert results[-1].policy_diagnostics["final_level"] >= 1


@pytest.mark.skipif(not MODEL_PATH or not SAMPLE_PATH, reason="model validation paths are not set")
def test_real_model_preserves_decisions_after_streaming_48khz_round_trip() -> None:
    with wave.open(str(SAMPLE_PATH), "rb") as source:
        assert source.getparams()[:3] == (1, 2, 16_000)
        canonical = source.readframes(source.getnframes())

    canonical_samples = np.frombuffer(canonical, dtype="<i2")
    browser_samples = soxr.resample(canonical_samples, 16_000, 48_000, quality="HQ").astype("<i2")
    normalizer = StreamingPcmNormalizer(PcmInputFormat(48_000))
    normalized_frames = []
    browser_pcm = browser_samples.tobytes()
    for offset in range(0, len(browser_pcm), 1_379):
        normalized_frames.extend(normalizer.push(browser_pcm[offset : offset + 1_379]))
    normalized_frames.extend(normalizer.flush())

    direct_model = SileroVadOnnx(Path(MODEL_PATH or ""))
    normalized_model = SileroVadOnnx(Path(MODEL_PATH or ""))
    direct_probabilities = []
    normalized_probabilities = []
    for sequence, normalized_frame in enumerate(normalized_frames):
        direct_frame = PcmFrame(
            sequence=sequence,
            data=canonical[sequence * PCM_FRAME_BYTES : (sequence + 1) * PCM_FRAME_BYTES],
        )
        direct_probabilities.append(direct_model.probability(direct_frame))
        normalized_probabilities.append(normalized_model.probability(normalized_frame))

    direct_decisions = np.asarray(direct_probabilities) >= 0.5
    normalized_decisions = np.asarray(normalized_probabilities) >= 0.5
    assert len(normalized_frames) == 1_875
    assert np.array_equal(direct_decisions, normalized_decisions)
    assert np.mean(np.abs(np.asarray(direct_probabilities) - normalized_probabilities)) < 0.001
