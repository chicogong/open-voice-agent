import wave
from pathlib import Path

import pytest

from open_voice_agent.vad.evaluation import VadSegment, detect_frames, validate_wave
from open_voice_agent.vad.frame import PCM_FRAME_BYTES, PcmFrame
from open_voice_agent.vad.policy import AdaptiveVadConfig, AdaptiveVadPolicy
from open_voice_agent.vad.processor import VadProcessor


class ScriptedModel:
    def __init__(self, probabilities: list[float]) -> None:
        self._probabilities = iter(probabilities)

    def probability(self, frame: PcmFrame) -> float:
        return next(self._probabilities)

    def reset(self) -> None:
        pass


def write_wave(path: Path, frames: int, *, sample_rate: int = 16_000) -> None:
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(bytes(PCM_FRAME_BYTES * frames))


def test_wave_replay_reports_probabilities_and_segments(tmp_path: Path) -> None:
    path = tmp_path / "sample.wav"
    write_wave(path, 8)
    model = ScriptedModel([0.8, 0.8, 0.1, 0.1, 0.8, 0.8, 0.1, 0.1])
    policy = AdaptiveVadPolicy(
        AdaptiveVadConfig(
            start_window_ms=64,
            start_ratio=1.0,
            end_silence_ms=64,
            min_speech_ms=32,
            pre_roll_ms=32,
            min_snr_db=-200,
        )
    )

    report = validate_wave(path, VadProcessor(model, policy))

    assert report.audio_duration_ms == 256
    assert report.processed_frames == 8
    assert report.probability_min == 0.1
    assert report.probability_max == 0.8
    assert report.speech_frames == 4
    assert report.model_speech_covered_frames == 4
    assert report.model_speech_coverage == 1.0
    assert report.detected_audio_ms == 256
    assert report.extra_audio_ms == 128
    assert len(report.segments) == 2
    assert report.segments[0].end_ms <= report.segments[1].start_ms
    assert report.as_dict()["segments"][0]["start_ms"] == 0


def test_wave_replay_rejects_wrong_format_and_empty_audio(tmp_path: Path) -> None:
    wrong_rate = tmp_path / "wrong-rate.wav"
    write_wave(wrong_rate, 1, sample_rate=8_000)
    with pytest.raises(ValueError, match="16000Hz"):
        validate_wave(wrong_rate, VadProcessor(ScriptedModel([0.0])))

    empty = tmp_path / "empty.wav"
    write_wave(empty, 0)
    with pytest.raises(ValueError, match="no audio"):
        validate_wave(empty, VadProcessor(ScriptedModel([])))


def test_detect_frames_returns_reset_endpoint_intervals() -> None:
    frames = tuple(PcmFrame(sequence=index, data=bytes(PCM_FRAME_BYTES)) for index in range(4))
    processor = VadProcessor(
        ScriptedModel([0.8, 0.8, 0.1, 0.1]),
        AdaptiveVadPolicy(
            AdaptiveVadConfig(
                start_window_ms=64,
                start_ratio=1.0,
                end_silence_ms=64,
                min_speech_ms=32,
                pre_roll_ms=32,
                min_snr_db=-200,
            )
        ),
    )

    assert detect_frames(frames, processor) == (VadSegment(start_ms=0, end_ms=128),)
