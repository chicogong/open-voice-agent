import wave
from pathlib import Path

from open_voice_agent.asr.evaluation import validate_asr_wave, validate_realtime_asr_wave
from open_voice_agent.asr.model import TranscriptUpdate
from open_voice_agent.vad.frame import PcmFrame


class CountingAsr:
    def __init__(self) -> None:
        self.frames = 0

    def accept(self, frame: PcmFrame) -> TranscriptUpdate | None:
        self.frames += 1
        if self.frames == 2:
            return TranscriptUpdate("partial", is_final=False)
        return None

    def finish(self) -> TranscriptUpdate:
        return TranscriptUpdate("final", is_final=True)

    def reset(self) -> None:
        self.frames = 0


def test_validate_asr_wave_normalizes_input_and_reports_timing(tmp_path: Path) -> None:
    audio = tmp_path / "input.wav"
    with wave.open(str(audio), "wb") as target:
        target.setnchannels(2)
        target.setsampwidth(2)
        target.setframerate(48_000)
        target.writeframes(bytes(48_000 * 2 * 2))

    report = validate_asr_wave(audio, CountingAsr())

    assert report.audio_duration_ms == 1_000
    assert report.processed_frames == 32
    assert report.partial_updates == 1
    assert report.final_text == "final"
    assert report.inference_ms >= 0
    assert report.realtime_factor >= 0
    assert report.as_dict()["audio_path"] == str(audio)


def test_validate_realtime_asr_wave_separates_partial_and_finish_latency(
    tmp_path: Path, monkeypatch
) -> None:
    audio = tmp_path / "input.wav"
    with wave.open(str(audio), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(16_000)
        target.writeframes(bytes(1_024 * 2))

    now = 100.0

    def perf_counter() -> float:
        return now

    def sleep(seconds: float) -> None:
        nonlocal now
        now += seconds

    monkeypatch.setattr("open_voice_agent.asr.evaluation.time.perf_counter", perf_counter)
    monkeypatch.setattr("open_voice_agent.asr.evaluation.time.sleep", sleep)

    report = validate_realtime_asr_wave(audio, CountingAsr())

    assert report.processed_frames == 2
    assert report.partial_updates == 1
    assert report.first_partial_ms == 32.0
    assert report.final_text == "final"
    assert report.feed_ms == 32.0
    assert report.finish_ms == 0.0
    assert report.total_ms == 32.0
    assert report.as_dict()["realtime_factor"] == 0.5
